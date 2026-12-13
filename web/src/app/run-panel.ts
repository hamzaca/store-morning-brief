import { CurrencyPipe, DecimalPipe, PercentPipe } from '@angular/common';
import { Component, computed, input } from '@angular/core';
import { Run, label, show } from './api';

/** How the agents produced a brief: cost, score against the planted issues, and each agent's steps. */
@Component({
  selector: 'app-run-panel',
  imports: [CurrencyPipe, DecimalPipe, PercentPipe],
  template: `
    @let r = run();
    <dl class="stats">
      <div><dt>Cost</dt><dd>{{ r.cost.cost_usd | currency: 'USD' : 'symbol' : '1.4-4' }}</dd></div>
      <div><dt>Model calls</dt><dd>{{ r.cost.calls }}<small>{{ r.cost.cache_hits }} served from cache</small></dd></div>
      <div><dt>Time</dt><dd>{{ r.latency_ms / 1000 | number: '1.1-1' }} s</dd></div>
      <div><dt>Tokens</dt><dd>{{ r.cost.input_tokens | number }}<small>in, {{ r.cost.output_tokens | number }} out</small></dd></div>
      <div><dt>Review</dt><dd>{{ review() }}</dd></div>
      <div><dt>Routing</dt><dd>{{ label(r.routing) }}</dd></div>
    </dl>

    <h3>Checked against the {{ r.metrics.n_issues }} issues planted in the data</h3>
    <p>Found {{ r.metrics.recall | percent }} of them. {{ r.metrics.precision | percent }} of the actions match a real issue,
      and {{ r.metrics.numeric_faithfulness | percent }} of the quoted numbers trace back to a tool result.</p>
    @if (r.metrics.missed.length) {
      <p>Missed: {{ r.metrics.missed.join(', ') }}</p>
    }
    @for (e of r.cost.events; track $index) {
      <p class="note">{{ e }}</p>
    }

    <table>
      <caption>Cost by agent</caption>
      <tbody>
        @for (c of costs(); track c.role) {
          <tr>
            <th scope="row">{{ label(c.role) }}</th>
            <td class="track"><span class="bar" [style.width.%]="c.share"></span></td>
            <td class="n">{{ c.usd | currency: 'USD' : 'symbol' : '1.4-4' }}</td>
          </tr>
        }
      </tbody>
    </table>

    <h3>What each agent did</h3>
    <ul role="list">
      @for (a of r.agents; track $index) {
        <li>
          <details>
            <summary>
              <strong>{{ label(a.role) }}</strong> on {{ a.model }}, {{ a.latency_ms / 1000 | number: '1.1-1' }} s
              @if (a.escalated) { <span>, escalated</span> }
              @if (!a.ok) { <span class="failed">, ✕ failed</span> }
            </summary>
            <ol>
              @for (s of a.steps; track $index) {
                <li>{{ s.thought }}
                  @for (c of s.tool_calls ?? []; track $index) { <code>{{ c.name }}({{ show(c.args) }})</code> }
                </li>
              }
            </ol>
            @if (a.error) { <p class="failed">{{ a.error }}</p> }
          </details>
        </li>
      }
    </ul>

    <h3>Findings the brief was written from</h3>
    <ul class="findings">
      @for (f of r.findings; track $index) {
        <li>{{ f.title }} <span class="sub">({{ label(f.type) }}, severity {{ f.severity }} of 3)</span></li>
      }
    </ul>
    @for (i of r.investigations; track $index) {
      <p class="cause"><strong>{{ i.finding }}:</strong> {{ i.root_cause }} <span class="sub">Confidence {{ i.confidence | percent }}.</span></p>
    }
  `,
  styles: `
    p { max-width: 68ch; }
    .track { width: 45%; vertical-align: middle; padding-right: 0; }
    summary { font-size: 0.95rem; }
    details ol { padding-left: 1.4rem; font-size: 0.9rem; color: var(--ink-2); }
    details code { display: block; margin: 0.2rem 0; color: var(--ink); }
    .failed { color: var(--critical); font-weight: 600; }
    .findings { padding-left: 1.1rem; }
    .cause { margin-top: 0.5rem; }
    .note { margin: 0.75rem 0 0; }
  `,
})
export class RunPanel {
  readonly run = input.required<Run>();
  protected readonly label = label;
  protected readonly show = show;

  protected readonly costs = computed(() => {
    const rows = Object.entries(this.run().cost.cost_by_role).sort((a, b) => b[1] - a[1]);
    const max = rows[0]?.[1] || 1;
    return rows.map(([role, usd]) => ({ role, usd, share: (usd / max) * 100 }));
  });

  protected readonly review = computed(() => {
    const c = this.run().critiques[0];
    return !c ? 'Skipped' : c.ok ? 'Approved' : 'Rewritten';
  });
}
