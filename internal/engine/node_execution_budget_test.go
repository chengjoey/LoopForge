package engine

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"testing"
	"time"

	"agentflow/internal/domain"
	"agentflow/internal/repo"
	"agentflow/internal/runtime"
)

func collectBudgetEvents() (*[]domain.TelemetryEvent, *sync.Mutex, func(domain.TelemetryEvent)) {
	var events []domain.TelemetryEvent
	var mu sync.Mutex
	return &events, &mu, func(event domain.TelemetryEvent) {
		mu.Lock()
		defer mu.Unlock()
		events = append(events, event)
	}
}

func budgetEventNames(events *[]domain.TelemetryEvent, mu *sync.Mutex) []string {
	mu.Lock()
	defer mu.Unlock()
	var names []string
	for _, event := range *events {
		names = append(names, event.Name)
	}
	return names
}

func TestAgentNodeBudgetEnv(t *testing.T) {
	t.Setenv(AgentNodeTimeoutEnv, "")
	t.Setenv(AgentNodeStallEnv, "")
	if got := agentNodeTimeout(); got != 0 {
		t.Fatalf("timeout default = %v, want disabled", got)
	}
	if got := agentNodeStallTimeout(); got != 0 {
		t.Fatalf("stall default = %v, want disabled", got)
	}
	t.Setenv(AgentNodeTimeoutEnv, "25s")
	t.Setenv(AgentNodeStallEnv, "7m")
	if got := agentNodeTimeout(); got != 25*time.Second {
		t.Fatalf("timeout = %v, want 25s", got)
	}
	if got := agentNodeStallTimeout(); got != 7*time.Minute {
		t.Fatalf("stall = %v, want 7m", got)
	}
	t.Setenv(AgentNodeTimeoutEnv, "0")
	t.Setenv(AgentNodeStallEnv, "bogus")
	if got := agentNodeTimeout(); got != 0 {
		t.Fatalf("0 should disable, got %v", got)
	}
	if got := agentNodeStallTimeout(); got != 0 {
		t.Fatalf("malformed should keep disabled default, got %v", got)
	}
}

func TestIsProgressEvent(t *testing.T) {
	cases := []struct {
		event domain.TelemetryEvent
		want  bool
	}{
		{domain.TelemetryEvent{Category: "tool", Name: "tool.call"}, true},
		{domain.TelemetryEvent{Category: "model", Name: "model.request"}, true},
		{domain.TelemetryEvent{Category: "verification", Name: "gate.submit.waiting_exit"}, true},
		{domain.TelemetryEvent{Category: "process", Name: "process.stdout"}, false},
		{domain.TelemetryEvent{Category: "process", Name: "process.stderr"}, false},
		{domain.TelemetryEvent{Category: "process", Name: "process.finished"}, false},
		{domain.TelemetryEvent{Name: ""}, false},
	}
	for _, tc := range cases {
		if got := isProgressEvent(tc.event); got != tc.want {
			t.Errorf("%s/%s = %v, want %v", tc.event.Category, tc.event.Name, got, tc.want)
		}
	}
}

func TestNodeBudgetDisabledRunsUnbounded(t *testing.T) {
	t.Setenv(AgentNodeTimeoutEnv, "0")
	t.Setenv(AgentNodeStallEnv, "0")
	events, mu, observe := collectBudgetEvents()
	b := newNodeExecutionBudget(observe)
	if b.enabled() {
		t.Fatal("budget should be disabled")
	}
	called := false
	out, err := b.run(context.Background(), func(ctx context.Context) (string, error) {
		called = true
		if ctx.Err() != nil {
			t.Fatal("disabled budget must not cancel the context")
		}
		return "done", nil
	})
	if !called || err != nil || out != "done" {
		t.Fatalf("out=%q err=%v called=%v", out, err, called)
	}
	if len(budgetEventNames(events, mu)) != 0 {
		t.Fatal("disabled budget should emit nothing")
	}
}

func TestNodeBudgetTimeoutStopsHungCLI(t *testing.T) {
	t.Setenv(AgentNodeTimeoutEnv, "30ms")
	t.Setenv(AgentNodeStallEnv, "0")
	events, mu, observe := collectBudgetEvents()
	b := newNodeExecutionBudget(observe)
	start := time.Now()
	out, err := b.run(context.Background(), func(ctx context.Context) (string, error) {
		<-ctx.Done()
		return "partial", ctx.Err()
	})
	elapsed := time.Since(start)
	if !errors.Is(err, errAgentExecutionTimeout) {
		t.Fatalf("err = %v, want timeout sentinel", err)
	}
	if runtime.IsSandboxInterrupt(err) {
		t.Fatal("budget expiry must NOT be treated as a sandbox interrupt/requeue")
	}
	if out != "partial" {
		t.Fatalf("output should be preserved, got %q", out)
	}
	if elapsed > 5*time.Second {
		t.Fatalf("hung CLI was not stopped promptly: %v", elapsed)
	}
	names := strings.Join(budgetEventNames(events, mu), ",")
	if !strings.Contains(names, "agent.execution.timeout") {
		t.Fatalf("missing timeout observability event in %q", names)
	}
}

func TestNodeBudgetStallStopsSilentCLI(t *testing.T) {
	t.Setenv(AgentNodeTimeoutEnv, "0")
	t.Setenv(AgentNodeStallEnv, "25ms")
	events, mu, observe := collectBudgetEvents()
	b := newNodeExecutionBudget(observe)
	_, err := b.run(context.Background(), func(ctx context.Context) (string, error) {
		// A MCP keepalive stream: raw stdout only, no semantic progress.
		<-ctx.Done()
		return "", ctx.Err()
	})
	if !errors.Is(err, errAgentExecutionStalled) {
		t.Fatalf("err = %v, want stalled sentinel", err)
	}
	names := strings.Join(budgetEventNames(events, mu), ",")
	if !strings.Contains(names, "agent.execution.stalled") {
		t.Fatalf("missing stalled observability event in %q", names)
	}
}

func TestNodeBudgetProgressResetsStall(t *testing.T) {
	t.Setenv(AgentNodeTimeoutEnv, "0")
	t.Setenv(AgentNodeStallEnv, "40ms")
	b := newNodeExecutionBudget(nil)
	_, err := b.run(context.Background(), func(ctx context.Context) (string, error) {
		deadline := time.Now().Add(120 * time.Millisecond)
		for time.Now().Before(deadline) {
			select {
			case <-ctx.Done():
				return "", ctx.Err()
			case <-time.After(10 * time.Millisecond):
				b.touch()
			}
		}
		return "finished", nil
	})
	if err != nil {
		t.Fatalf("continuous progress must not trip the stall limit, got %v", err)
	}
}

func TestNodeBudgetNormalCompletionIsNotReportedAsTimeout(t *testing.T) {
	// Regression for the timer/fn return race: an invocation that finishes
	// well inside its budget must never be turned into a timeout, and the
	// timer must not emit a late observability event after fn returned.
	t.Setenv(AgentNodeTimeoutEnv, "60ms")
	t.Setenv(AgentNodeStallEnv, "0")
	for i := 0; i < 20; i++ {
		events, mu, observe := collectBudgetEvents()
		b := newNodeExecutionBudget(observe)
		out, err := b.run(context.Background(), func(ctx context.Context) (string, error) {
			return "ok", nil
		})
		if err != nil || out != "ok" {
			t.Fatalf("iteration %d: out=%q err=%v", i, out, err)
		}
		if names := budgetEventNames(events, mu); len(names) != 0 {
			t.Fatalf("iteration %d: late budget events %v", i, names)
		}
	}
}

func TestNodeBudgetParentCancelKeepsInterruptSemantics(t *testing.T) {
	t.Setenv(AgentNodeTimeoutEnv, "1h")
	t.Setenv(AgentNodeStallEnv, "0")
	b := newNodeExecutionBudget(nil)
	parent, cancel := context.WithCancel(context.Background())
	cancel()
	_, err := b.run(parent, func(ctx context.Context) (string, error) {
		<-ctx.Done()
		return "", ctx.Err()
	})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("a parent cancellation must remain a normal interrupt, got %v", err)
	}
}

func TestBudgetErrorsSkipAutoRetryAndReachFailedAlert(t *testing.T) {
	// Stage three: node.failed is the event the notification pipeline maps to
	// the "failed" alert. A budget expiry must not be swallowed by auto-retry,
	// and must not be mistaken for a sandbox interrupt (which requeues).
	wrapped := []error{
		fmt.Errorf("节点执行超过 30m 未完成：%w", errAgentExecutionTimeout),
		fmt.Errorf("节点连续 10m 无进展：%w", errAgentExecutionStalled),
	}
	for _, err := range wrapped {
		if shouldRetryFailedAttempt(domain.WorkflowNode{MaxAttempts: 5}, 1, err) {
			t.Fatalf("budget error must not be auto-retried: %v", err)
		}
		if runtime.IsSandboxInterrupt(err) {
			t.Fatalf("budget error must not be requeued as an interrupt: %v", err)
		}
	}
	if !shouldRetryFailedAttempt(domain.WorkflowNode{MaxAttempts: 5}, 1, errors.New("ordinary failure")) {
		t.Fatal("ordinary failures should still be retryable")
	}
}

func TestBudgetExpiryPersistsFailedNodeAndAlertEvent(t *testing.T) {
	// Integration: the failure settlement must write a terminal failed node
	// with a node.failed event (which notificationTrigger maps to the "failed"
	// alert), not a pending retry or a stuck running node.
	s, err := repo.OpenTest()
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	e := leaseEngine(t, s, "budget-owner")
	r := leaseRun(t, s, "run-budget-expiry", "running", "running")
	r.Nodes["node"].Attempt = 1
	if err := s.PutRun(r); err != nil {
		t.Fatal(err)
	}
	owned, err := e.acquireLease(r)
	if err != nil {
		t.Fatal(err)
	}
	budgetErr := fmt.Errorf("节点执行超过 30m 未完成：%w", errAgentExecutionTimeout)
	e.nodeFailedAt(r.ID, domain.WorkflowNode{ID: "node", Name: "审查", MaxAttempts: 5}, 1, owned.Generation, budgetErr, false)
	got, _ := s.RunState(r.ID)
	nr := got.Nodes["node"]
	if nr.Status != "failed" {
		t.Fatalf("node status = %q, want failed (alert would never fire)", nr.Status)
	}
	if !strings.Contains(nr.Error, "节点执行超过") {
		t.Fatalf("actionable reason missing: %q", nr.Error)
	}
	found := false
	for _, event := range got.Events {
		if event.Type == "node.failed" {
			found = true
		}
	}
	if !found {
		t.Fatalf("missing node.failed event: %+v", got.Events)
	}
}
