package engine

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"agentflow/internal/domain"
	"agentflow/internal/procwatch"
)

// Node execution budgets are a generic backstop against a node staying
// "running" forever when no protocol result and no submit_gate_result ever
// arrive (for example a CLI hung before it produced any telemetry). Both
// limits default to off so deployments can opt in after sizing their longest
// legitimate task; see docs/deployment.md for recommended values.
const (
	AgentNodeTimeoutEnv = "AGENTFLOW_AGENT_NODE_TIMEOUT"
	AgentNodeStallEnv   = "AGENTFLOW_AGENT_NODE_STALL_TIMEOUT"

	DefaultAgentNodeTimeout = time.Duration(0)
	DefaultAgentNodeStall   = time.Duration(0)

	agentStallCheckInterval = 30 * time.Second
)

var (
	// These sentinels are deliberately distinct from context.Canceled: a
	// budget expiry is a real node failure, not a deploy/restart interrupt,
	// and must not be routed into requeueInterruptedNode forever.
	errAgentExecutionTimeout = errors.New("agent node execution deadline exceeded")
	errAgentExecutionStalled = errors.New("agent node made no progress")
)

func agentNodeTimeout() time.Duration {
	return procwatch.DurationEnv(AgentNodeTimeoutEnv, DefaultAgentNodeTimeout)
}

func agentNodeStallTimeout() time.Duration {
	return procwatch.DurationEnv(AgentNodeStallEnv, DefaultAgentNodeStall)
}

// isProgressEvent reports telemetry that proves the CLI is doing work. Raw
// process stdout/stderr is excluded: MCP keepalive polls and other silent
// background chatter must not keep a hung node alive.
func isProgressEvent(event domain.TelemetryEvent) bool {
	if event.Name == "" || event.Category == "process" || strings.HasPrefix(event.Name, "process.") {
		return false
	}
	return true
}

// nodeExecutionBudget bounds one node's CLI invocation with an overall
// deadline and an optional "no progress" stall limit.
type nodeExecutionBudget struct {
	timeout      time.Duration
	stall        time.Duration
	lastActivity atomic.Int64
	observe      func(domain.TelemetryEvent)
}

func newNodeExecutionBudget(observe func(domain.TelemetryEvent)) *nodeExecutionBudget {
	b := &nodeExecutionBudget{
		timeout: agentNodeTimeout(),
		stall:   agentNodeStallTimeout(),
		observe: observe,
	}
	b.touch()
	return b
}

func (b *nodeExecutionBudget) touch() {
	b.lastActivity.Store(time.Now().UnixNano())
}

func (b *nodeExecutionBudget) idle() time.Duration {
	return time.Since(time.Unix(0, b.lastActivity.Load()))
}

func (b *nodeExecutionBudget) enabled() bool {
	return b.timeout > 0 || b.stall > 0
}

// run executes fn with a bounded context. Only execCtx is canceled on expiry;
// the caller keeps its parent context for failure settlement. The returned
// error wraps a private sentinel so runtime.IsSandboxInterrupt reports false
// and the node is marked failed with an actionable message instead of being
// requeued as a deployment interrupt.
func (b *nodeExecutionBudget) run(ctx context.Context, fn func(context.Context) (string, error)) (string, error) {
	if !b.enabled() {
		return fn(ctx)
	}
	execCtx, cancel := context.WithCancelCause(ctx)
	defer cancel(nil)
	b.touch()
	done := make(chan struct{})
	defer close(done)
	var (
		mu       sync.Mutex
		tripped  bool
		finished bool
		cause    error
	)
	// trip and the fn-return path below race for the same lock: whichever
	// wins decides the outcome. Canceling inside the lock makes the "budget
	// expired" state atomic with respect to fn observing its context.
	trip := func(c error, name, message string, attributes map[string]any) {
		mu.Lock()
		if tripped || finished {
			mu.Unlock()
			return
		}
		tripped = true
		cause = c
		cancel(c)
		mu.Unlock()
		if b.observe != nil {
			b.observe(domain.TelemetryEvent{
				Category:   "error",
				Name:       name,
				Phase:      "finish",
				Level:      "error",
				Message:    message,
				Attributes: attributes,
			})
		}
	}
	if b.timeout > 0 {
		timer := time.NewTimer(b.timeout)
		defer timer.Stop()
		go func() {
			select {
			case <-timer.C:
				trip(errAgentExecutionTimeout, "agent.execution.timeout",
					fmt.Sprintf("节点执行超过 %s 未完成，已终止并按失败结算", b.timeout),
					map[string]any{"timeout": b.timeout.String()})
			case <-done:
			case <-execCtx.Done():
			}
		}()
	}
	if b.stall > 0 {
		interval := agentStallCheckInterval
		if b.stall < interval {
			interval = b.stall
		}
		go func() {
			ticker := time.NewTicker(interval)
			defer ticker.Stop()
			for {
				select {
				case <-ticker.C:
					if idle := b.idle(); idle >= b.stall {
						trip(errAgentExecutionStalled, "agent.execution.stalled",
							fmt.Sprintf("节点连续 %s 无任何进展，已终止并按失败结算", idle.Round(time.Second)),
							map[string]any{"stall": b.stall.String(), "idle": idle.String()})
						return
					}
				case <-done:
					return
				case <-execCtx.Done():
					return
				}
			}
		}()
	}
	output, err := fn(execCtx)
	mu.Lock()
	fnWon := !tripped
	finished = true
	trippedCause := cause
	mu.Unlock()
	// A successful (or business-failing) invocation that returned before any
	// budget trip wins outright: its own error is authoritative. Only a trip
	// that won the race reclassifies the cancellation as a budget failure.
	if fnWon {
		return output, err
	}
	switch {
	case errors.Is(trippedCause, errAgentExecutionTimeout):
		return output, fmt.Errorf("节点执行超过 %s 未完成：%w", b.timeout, errAgentExecutionTimeout)
	case errors.Is(trippedCause, errAgentExecutionStalled):
		return output, fmt.Errorf("节点连续 %s 无进展：%w", b.stall, errAgentExecutionStalled)
	}
	return output, err
}
