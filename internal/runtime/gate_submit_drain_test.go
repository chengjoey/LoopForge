package runtime

import (
	"context"
	"errors"
	"strings"
	"sync"
	"testing"
	"time"

	"agentflow/internal/domain"
)

func boolPtr(v bool) *bool { return &v }

// gateToolEvent builds the telemetry a CLI emits when submit_gate_result
// finishes. Name variants cover namespaced MCP tool names.
func gateToolEvent(name string, success *bool) domain.TelemetryEvent {
	return domain.TelemetryEvent{
		Category:   "tool",
		Name:       "tool.call",
		Phase:      "finish",
		ToolCallID: "call-1",
		Tool: &domain.ToolObservation{
			Name:      name,
			Operation: "tool.result",
			CallID:    "call-1",
			Success:   success,
		},
	}
}

func signalClosed(ch <-chan struct{}) bool {
	select {
	case <-ch:
		return true
	default:
		return false
	}
}

func TestGateSubmittedSignalFromToolCall(t *testing.T) {
	cases := []struct {
		name    string
		event   domain.TelemetryEvent
		wantHit bool
	}{
		{"plain success", gateToolEvent("submit_gate_result", boolPtr(true)), true},
		{"namespaced success", gateToolEvent("mcp__agentflow-gate__submit_gate_result", boolPtr(true)), true},
		{"failed submit", gateToolEvent("submit_gate_result", boolPtr(false)), false},
		{"unknown success", gateToolEvent("submit_gate_result", nil), false},
		{"other tool", gateToolEvent("read_file", boolPtr(true)), false},
		{"start phase", domain.TelemetryEvent{Category: "tool", Name: "tool.call", Phase: "start",
			Tool: &domain.ToolObservation{Name: "submit_gate_result", Success: boolPtr(true)}}, false},
		{"not a tool", domain.TelemetryEvent{Category: "output", Name: "agent.output", Phase: "finish"}, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			a := newProtocolAdapter(domain.ExecutorDefinition{Kind: "claude-code", Protocol: "stream-json"}, nil)
			if a.GateSubmitted() == nil {
				t.Fatal("gate signal channel must be initialized")
			}
			a.emit(tc.event)
			if got := signalClosed(a.GateSubmitted()); got != tc.wantHit {
				t.Fatalf("signal closed = %v, want %v", got, tc.wantHit)
			}
		})
	}
}

func TestGateSubmittedSignalClosesOnce(t *testing.T) {
	a := newProtocolAdapter(domain.ExecutorDefinition{Kind: "claude-code", Protocol: "stream-json"}, nil)
	a.emit(gateToolEvent("submit_gate_result", boolPtr(true)))
	a.emit(gateToolEvent("submit_gate_result", boolPtr(true)))
	if !signalClosed(a.GateSubmitted()) {
		t.Fatal("signal should be closed")
	}
}

func TestWaitForTerminalDrainSignals(t *testing.T) {
	t.Run("result frame starts drain", func(t *testing.T) {
		result := make(chan struct{})
		close(result)
		start := time.Now()
		if !waitForTerminalDrain(context.Background(), result, nil, nil, 5*time.Millisecond) {
			t.Fatal("result frame should start the drain")
		}
		if time.Since(start) < 2*time.Millisecond {
			t.Fatal("conversation drain grace was not honored")
		}
	})
	t.Run("gate submit starts drain", func(t *testing.T) {
		gate := make(chan struct{})
		close(gate)
		if !waitForTerminalDrain(context.Background(), nil, gate, nil, 5*time.Millisecond) {
			t.Fatal("gate submit should start the drain")
		}
	})
	t.Run("context cancel wins", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		if waitForTerminalDrain(ctx, nil, nil, nil, time.Hour) {
			t.Fatal("canceled context must not report a completed drain")
		}
	})
	t.Run("no signal until fired", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Millisecond)
		defer cancel()
		if waitForTerminalDrain(ctx, nil, nil, nil, time.Hour) {
			t.Fatal("absent terminal signal must not stop the process")
		}
	})
}

func TestGateSubmitDrainEnv(t *testing.T) {
	t.Setenv(GateSubmitDrainEnv, "")
	if got := gateSubmitDrain(); got != DefaultGateSubmitDrain {
		t.Fatalf("default = %v, want %v", got, DefaultGateSubmitDrain)
	}
	t.Setenv(GateSubmitDrainEnv, "0")
	if got := gateSubmitDrain(); got != 0 {
		t.Fatalf("zero should disable the signal, got %v", got)
	}
	t.Setenv(GateSubmitDrainEnv, "37ms")
	if got := gateSubmitDrain(); got != 37*time.Millisecond {
		t.Fatalf("configured = %v, want 37ms", got)
	}
	t.Setenv(GateSubmitDrainEnv, "nonsense")
	if got := gateSubmitDrain(); got != DefaultGateSubmitDrain {
		t.Fatalf("malformed = %v, want default", got)
	}
}

// hangingSandbox simulates a CLI that submitted its gate result and then hung
// in MCP stdio shutdown: it emits the tool event, then blocks until the runner
// cancels the execution context.
type hangingSandbox struct {
	workspace string
	events    []domain.TelemetryEvent
	entered   chan struct{}
	once      sync.Once
}

func (s *hangingSandbox) ID() string                  { return "gate-hang" }
func (s *hangingSandbox) Workspace() string           { return s.workspace }
func (s *hangingSandbox) Close(context.Context) error { return nil }
func (s *hangingSandbox) Exec(ctx context.Context, _ CommandSpec, sink EventSink) (string, error) {
	s.once.Do(func() { close(s.entered) })
	for _, event := range s.events {
		sink(event)
	}
	<-ctx.Done()
	return "partial output", ctx.Err()
}

func TestExecutorRunStopsAfterGateSubmitWithoutResultFrame(t *testing.T) {
	t.Setenv(GateSubmitDrainEnv, "20ms")
	sb := &hangingSandbox{
		workspace: t.TempDir(),
		entered:   make(chan struct{}),
		events: []domain.TelemetryEvent{
			gateToolEvent("mcp__agentflow-gate__submit_gate_result", boolPtr(true)),
		},
	}
	var mu sync.Mutex
	var observed []domain.TelemetryEvent
	sink := func(event domain.TelemetryEvent) {
		mu.Lock()
		defer mu.Unlock()
		observed = append(observed, event)
	}
	runner := NewExecutorRunner()
	start := time.Now()
	_, err := runner.Run(context.Background(), sb, "inv-gate-hang",
		domain.ExecutorDefinition{Kind: "custom", Binary: "custom", Protocol: "jsonl"},
		domain.AgentDefinition{ID: "a"}, domain.AgentAssetBundle{}, "prompt",
		InvocationOptions{GateResultPath: ".agentflow/gate-results/a/attempt-1.json"}, sink)
	elapsed := time.Since(start)
	if err != nil {
		t.Fatalf("gate-submitted CLI must settle normally, got err=%v", err)
	}
	if elapsed > 5*time.Second {
		t.Fatalf("run hung for %v, expected the configured drain", elapsed)
	}
	mu.Lock()
	defer mu.Unlock()
	var names, messages []string
	for _, event := range observed {
		names = append(names, event.Name)
		messages = append(messages, event.Message)
	}
	joinedNames := strings.Join(names, ",")
	for _, want := range []string{"gate.submit.waiting_exit", "gate.submit.forced_exit"} {
		if !strings.Contains(joinedNames, want) {
			t.Fatalf("missing observability event %q in %q", want, joinedNames)
		}
	}
	// The runner must defer to gate verification instead of claiming success
	// from the forced termination: the engine still reads and validates the
	// gate result through its existing settlement path.
	if !strings.Contains(strings.Join(messages, ","), "deferring to gate verification") {
		t.Fatalf("expected the existing gate-verification settlement path, messages=%v", messages)
	}
}

func TestExecutorRunWithoutGateResultPathKeepsWaiting(t *testing.T) {
	t.Setenv(GateSubmitDrainEnv, "20ms")
	sb := &hangingSandbox{
		workspace: t.TempDir(),
		entered:   make(chan struct{}),
		events: []domain.TelemetryEvent{
			gateToolEvent("submit_gate_result", boolPtr(true)),
		},
	}
	runner := NewExecutorRunner()
	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Millisecond)
	defer cancel()
	_, err := runner.Run(ctx, sb, "inv-no-gate-path",
		domain.ExecutorDefinition{Kind: "custom", Binary: "custom", Protocol: "jsonl"},
		domain.AgentDefinition{ID: "a"}, domain.AgentAssetBundle{}, "prompt",
		InvocationOptions{}, nil)
	if !errors.Is(err, context.DeadlineExceeded) && !errors.Is(err, context.Canceled) {
		t.Fatalf("without a gate result path the caller context should still own the lifetime, got %v", err)
	}
}

func TestExecutorRunDrainDisabledKeepsOldBehavior(t *testing.T) {
	// AGENTFLOW_GATE_SUBMIT_DRAIN_TIMEOUT=0 must restore the pre-fix behavior:
	// the gate signal is not armed, so a hung CLI is only stopped by the
	// caller's own context.
	t.Setenv(GateSubmitDrainEnv, "0")
	sb := &hangingSandbox{
		workspace: t.TempDir(),
		entered:   make(chan struct{}),
		events: []domain.TelemetryEvent{
			gateToolEvent("submit_gate_result", boolPtr(true)),
		},
	}
	runner := NewExecutorRunner()
	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Millisecond)
	defer cancel()
	_, err := runner.Run(ctx, sb, "inv-drain-off",
		domain.ExecutorDefinition{Kind: "custom", Binary: "custom", Protocol: "jsonl"},
		domain.AgentDefinition{ID: "a"}, domain.AgentAssetBundle{}, "prompt",
		InvocationOptions{GateResultPath: ".agentflow/gate-results/a/attempt-1.json"}, nil)
	if !errors.Is(err, context.DeadlineExceeded) && !errors.Is(err, context.Canceled) {
		t.Fatalf("disabled drain should leave lifetime to the caller, got %v", err)
	}
}

func TestTerminalDrainDeadlineForNonCodeBuddy(t *testing.T) {
	t.Setenv(GateSubmitDrainEnv, "15ms")
	o := NewProtocolObserver(domain.ExecutorDefinition{Kind: "claude-code", Protocol: "stream-json"}, nil)
	deadline := o.TerminalDrainDeadline(context.Background())
	if deadline == nil {
		t.Fatal("non-CodeBuddy executor must get a live drain deadline")
	}
	o.Handle(gateToolEvent("submit_gate_result", boolPtr(true)))
	select {
	case <-deadline:
	case <-time.After(2 * time.Second):
		t.Fatal("gate submit did not stop the non-CodeBuddy runner task")
	}
}

func TestGateResultPathIsSafeForGateMCP(t *testing.T) {
	// The fix keys the drain off GateResultPath. materializeGateMCP rejects
	// absolute and escaping paths, so the signal can never be armed for a
	// path outside the workspace.
	for _, bad := range []string{"/tmp/gate.json", "../gate.json", ""} {
		if _, err := materializeGateMCP(t.TempDir(), "cfg", "bin", bad, "runner"); err == nil {
			t.Fatalf("path %q should be rejected", bad)
		}
	}
}
