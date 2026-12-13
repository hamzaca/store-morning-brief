import { CurrencyPipe, DecimalPipe, PercentPipe, formatCurrency, formatDate, formatNumber } from '@angular/common';
import { httpResource } from '@angular/common/http';
import { Component, computed, input, signal } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { RouterLink } from '@angular/router';
import { Meta, Usage, UsageRow, daysAgo, errorText, filled, isoDay, label } from './api';
import { Columns, Point } from './columns';

/** One breakdown of the usage: a ranked table with a bar for the share of the largest row. */
@Component({
  selector: 'app-usage-table',
  imports: [CurrencyPipe, DecimalPipe, PercentPipe],
  template: `
    <div class="scroll" tabindex="0" role="region" [attr.aria-label]="caption()">
      <table>
        <caption>{{ caption() }}</caption>
        <thead>
          <tr>
            <th scope="col">{{ first() }}</th>
            <th scope="col" class="track"><span class="visually-hidden">{{ byTokens() ? 'Tokens' : 'Cost' }}, as a bar</span></th>
            <th scope="col" class="n">Cost</th>
            <th scope="col" class="n">Briefs</th>
            <th scope="col" class="n">Calls</th>
            <th scope="col" class="n">Tokens in</th>
            <th scope="col" class="n">Tokens out</th>
            <th scope="col" class="n">From cache</th>
          </tr>
        </thead>
        <tbody>
          @for (r of shown(); track r.row.key) {
            <tr>
              <th scope="row">{{ r.name }} @if (r.sub) { <span class="sub">{{ r.sub }}</span> }</th>
              <td class="track"><span class="bar" [style.width.%]="r.share" [style.visibility]="r.share ? 'visible' : 'hidden'"></span></td>
              <td class="n">{{ r.row.cost_usd | currency: 'USD' : 'symbol' : '1.4-4' }}</td>
              <td class="n">{{ r.row.briefs | number }}</td>
              <td class="n">{{ r.row.calls | number }}</td>
              <td class="n">{{ r.row.input_tokens | number }}</td>
              <td class="n">{{ r.row.output_tokens | number }}</td>
              <td class="n">{{ r.row.cache_hits / r.row.calls | percent }}</td>
            </tr>
          }
        </tbody>
      </table>
    </div>
  `,
  styles: `
    /* fixed columns: the bars of the tables below one another start and end at the same place */
    table { table-layout: fixed; min-width: 46rem; }
    th:first-child { width: 24%; }
    .track { width: 22%; vertical-align: middle; }
    th .sub { font-size: 0.85em; margin-left: 0.3rem; }
  `,
})
export class UsageTable {
  readonly rows = input.required<UsageRow[]>();
  readonly caption = input.required<string>();
  readonly first = input.required<string>();
  /** Bars follow tokens when nothing was billed (local models cost $0). */
  readonly byTokens = input(false);
  /** Display names for the keys, e.g. store names. */
  readonly names = input<Record<string, string>>({});
  readonly missing = input('Not tied to one');

  protected readonly shown = computed(() => {
    const size = (r: UsageRow) => (this.byTokens() ? r.input_tokens + r.output_tokens : r.cost_usd);
    const max = Math.max(0, ...this.rows().map(size)) || 1;
    return this.rows().map((row) => {
      const named = row.key ? this.names()[row.key] : undefined;
      return {
        row, share: (size(row) / max) * 100,
        name: row.key === null ? this.missing() : named ?? row.key,
        sub: named && named.toLowerCase() !== row.key ? row.key : row.provider,   // "Paris La Defense S03", but not "Writer writer"
      };
    });
  });
}

/** What the agents cost: every model call made for this app, by store, model, agent, user and day. */
@Component({
  selector: 'app-usage',
  imports: [FormsModule, RouterLink, CurrencyPipe, DecimalPipe, PercentPipe, UsageTable, Columns],
  templateUrl: './usage.html',
  styles: `
    .lead { margin: 0.5rem 0 1.5rem; }
    .stats { margin-bottom: 2rem; }
    h2 { margin-top: 2.5rem; }
    .scope { margin-top: 2.5rem; font-size: 0.9rem; }
  `,
})
export class UsagePage {
  protected readonly from = signal(daysAgo(29));
  protected readonly to = signal(isoDay(new Date()));
  protected readonly presets = [{ days: 7, text: 'Last 7 days' }, { days: 30, text: 'Last 30 days' }, { days: 0, text: 'All time' }];

  protected readonly usage = httpResource<Usage>(() => ({ url: '/api/admin/usage', params: filled({ date_from: this.from(), date_to: this.to() }) }));
  protected readonly u = computed(() => (this.usage.hasValue() ? this.usage.value() : undefined));
  private readonly meta = httpResource<Meta>(() => '/api/meta');
  protected readonly storeNames = computed(() =>
    Object.fromEntries((this.meta.hasValue() ? this.meta.value().stores : []).map((s) => [s.store_id, s.name])));
  protected readonly agentNames = computed(() =>
    Object.fromEntries((this.u()?.by_agent ?? []).map((r) => [r.key ?? '', label(r.key ?? '')])));

  /** With only free (local) models there is no cost to rank by: the bars and the chart follow tokens instead. */
  protected readonly byTokens = computed(() => !this.u()?.total.cost_usd);
  /** One point per day of the period, also the days without calls: a gap in use must look like a gap. */
  protected readonly days = computed<Point[]>(() => {
    const rows = this.u()?.by_day ?? [];
    if (!rows.length) return [];
    const byDay = new Map(rows.map((r) => [r.key!, r]));
    const end = this.to() || rows.at(-1)!.key!;
    const out: Point[] = [];
    // shortcut: at most 366 columns, a longer period is cut at its start; switch to weeks if anyone needs years
    for (let d = new Date(`${this.from() || rows[0].key}T00:00`); isoDay(d) <= end && out.length < 366; d.setDate(d.getDate() + 1)) {
      const r = byDay.get(isoDay(d));
      out.push({
        label: formatDate(d, 'EEE d MMM', 'en-US'),
        value: !r ? 0 : this.byTokens() ? r.input_tokens + r.output_tokens : r.cost_usd,
        text: !r ? 'no model calls' : `${formatCurrency(r.cost_usd, 'en-US', '$', 'USD', '1.4-4')}, `
          + `${formatNumber(r.calls, 'en-US')} calls, ${formatNumber(r.input_tokens + r.output_tokens, 'en-US')} tokens`,
      });
    }
    return out;
  });
  protected readonly errorText = errorText;

  protected last(days: number): void {
    this.from.set(days ? daysAgo(days - 1) : '');
    this.to.set(days ? isoDay(new Date()) : '');
  }

  protected isLast(days: number): boolean {
    return days ? this.from() === daysAgo(days - 1) && this.to() === isoDay(new Date()) : !this.from() && !this.to();
  }
}
