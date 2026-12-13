import { CurrencyPipe, DatePipe, DecimalPipe, PercentPipe } from '@angular/common';
import { httpResource } from '@angular/common/http';
import { Component, computed } from '@angular/core';
import { Bench, errorText } from './api';

/** The latest benchmark run: what each configuration costs, and what quality it keeps. */
@Component({
  selector: 'app-bench',
  imports: [CurrencyPipe, DatePipe, DecimalPipe, PercentPipe],
  templateUrl: './bench.html',
  styles: `
    .lead { margin: 0.6rem 0 0.4rem; font-size: 1.15rem; max-width: 62ch; }
    .track { width: 22%; min-width: 6rem; vertical-align: middle; }
    .tag { font-size: 0.8rem; font-weight: 650; color: var(--pitch); border: 1px solid var(--pitch); border-radius: 3px; padding: 0 0.35em; margin-left: 0.4rem; white-space: nowrap; }
    .tag.pick { background: var(--pitch); color: #fff; }   /* yellow is kept for priority 1 */
    small { color: var(--ink-2); }
  `,
})
export class BenchPage {
  protected readonly bench = httpResource<Bench>(() => '/api/bench');
  protected readonly b = computed(() => (this.bench.hasValue() ? this.bench.value() : undefined));
  protected readonly errorText = errorText;

  protected readonly rows = computed(() => {
    const b = this.b();
    if (!b) return [];
    const max = Math.max(...Object.values(b.configs).map((c) => c.cost_per_brief)) || 1;
    return Object.entries(b.configs).map(([name, c]) => ({ name, c, share: (c.cost_per_brief / max) * 100 }));
  });

  /** The recommended configuration next to the baseline, when they differ. */
  protected readonly pick = computed(() => {
    const b = this.b();
    const rec = b?.recommended ? b.configs[b.recommended] : undefined;
    const base = b?.configs[b.baseline];
    return b && rec && base && b.recommended !== b.baseline && base.cost_per_brief > 0
      ? { name: b.recommended!, rec, base, ratio: rec.cost_per_brief / base.cost_per_brief } : undefined;
  });
}
