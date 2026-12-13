import { DatePipe, DecimalPipe, formatCurrency, formatDate, formatNumber } from '@angular/common';
import { HttpClient, httpResource } from '@angular/common/http';
import { Component, computed, inject, linkedSignal, signal } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { firstValueFrom } from 'rxjs';
import { LogEvent, LogStats, Logs, Meta, daysAgo, errorText, filled, show, words } from './api';
import { Columns, Point } from './columns';

const PAGE = 50;
interface LlmUsage { calls: number; cost_usd: number; input_tokens: number; output_tokens: number; models: string[] }

/** Who did what: sign-ins, refusals, briefs read by stores, generations with their cost, edits and settings changes. */
@Component({
  selector: 'app-activity',
  imports: [FormsModule, DatePipe, DecimalPipe, Columns],
  templateUrl: './activity.html',
  styles: `
    .lead { margin: 0.5rem 0 1.5rem; }
    .stats { margin-bottom: 1.5rem; }
    h2 { margin: 2.5rem 0 0.75rem; }
    .picker { margin: 0 0 0.5rem; }
    .picker label { min-width: 9rem; flex: 1 1 9rem; max-width: 14rem; }
    td details { margin: 0; }
    td summary { padding: 0; }
    .detail { display: grid; grid-template-columns: repeat(auto-fill, minmax(12rem, 1fr)); gap: 0.4rem 1.5rem; padding: 0.5rem 0; }
    .detail dt { color: var(--ink-2); font-size: 0.8rem; }
    .detail dd { overflow-wrap: anywhere; }
    .pager { display: flex; align-items: center; gap: 0.75rem; margin-top: 1rem; }
    .people { max-width: 44rem; }
    .purge { display: flex; flex-wrap: wrap; align-items: end; gap: 0.75rem 1rem; margin-top: 0.75rem; }
    .purge label { min-width: 11rem; }
    .message { min-height: 1.5rem; margin-top: 0.5rem; font-weight: 600; color: var(--good); }
    .message.bad { color: var(--critical); }
  `,
})
export class ActivityPage {
  private readonly http = inject(HttpClient);

  // filters, all in the one row above the table
  protected readonly username = signal('');
  protected readonly action = signal('');
  protected readonly status = signal('');
  protected readonly store = signal('');
  protected readonly from = signal('');
  protected readonly to = signal('');
  protected readonly search = signal('');
  private readonly filters = computed(() => filled({
    username: this.username(), action: this.action(), status: this.status(), store: this.store(),
    date_from: this.from(), date_to: this.to(), search: this.search().trim(),
  }));
  /** The page restarts at the newest events whenever a filter changes. */
  protected readonly offset = linkedSignal(() => (this.filters(), 0));
  protected readonly page = PAGE;

  protected readonly logs = httpResource<Logs>(() => ({ url: '/api/admin/logs', params: { ...this.filters(), limit: PAGE, offset: this.offset() } }));
  protected readonly l = computed(() => (this.logs.hasValue() ? this.logs.value() : undefined));
  protected readonly stats = httpResource<LogStats>(() => '/api/admin/logs/stats');
  protected readonly s = computed(() => (this.stats.hasValue() ? this.stats.value() : undefined));
  private readonly meta = httpResource<Meta>(() => '/api/meta');
  protected readonly stores = computed(() => (this.meta.hasValue() ? this.meta.value().stores : []));
  protected readonly filtered = computed(() => Object.keys(this.filters()).length > 0);

  protected readonly days = computed<Point[]>(() => (this.s()?.daily ?? []).map((d) => ({
    label: formatDate(d.date, 'EEE d MMM', 'en-US'), value: d.n,
    text: `${d.n} events` + (d.failed ? `, ${d.failed} failed` : ''),
  })));

  protected readonly purgeBefore = signal(daysAgo(90));
  protected readonly busy = signal(false);
  protected readonly message = signal<{ text: string; bad?: boolean } | null>(null);

  protected readonly words = words;
  protected readonly errorText = errorText;
  protected readonly entries = Object.entries;

  protected chip(status: LogEvent['status']): string {
    return { Success: 'published', Ongoing: 'draft', Failed: 'failed' }[status];
  }

  /** The one line worth reading without opening the event. */
  protected summary(e: LogEvent): string {
    const d = e.detail;
    const u = d['llm_usage'] as LlmUsage | undefined;
    const parts = [
      d['message'], d['date'] && `brief of ${formatDate(d['date'] as string, 'd MMM', 'en-US')}`, d['headline'] && `"${d['headline']}"`,
      d['role'] && `as ${d['role']}`, d['routing'] && `${d['routing']} routing`,
      u && `${u.calls} calls, ${formatNumber(u.input_tokens + u.output_tokens, 'en-US')} tokens, ${formatCurrency(u.cost_usd, 'en-US', '$', 'USD', '1.4-4')}`,
      d['changed'] && `changed ${Object.keys(d['changed'] as object).join(', ').replace(/_/g, ' ')}`,
      d['deleted'] !== undefined && `${d['deleted']} events deleted`,
    ];
    return parts.filter(Boolean).join(' · ');
  }

  /** A value of the detail. One level of nesting reads as "key: value" pairs, deeper ones stay JSON. */
  protected pretty(v: unknown): string {
    return v !== null && typeof v === 'object' && !Array.isArray(v)
      ? Object.entries(v).map(([k, x]) => `${k.replace(/_/g, ' ')}: ${show(x)}`).join(', ') : show(v);
  }

  protected seconds(e: LogEvent): number | null {
    return typeof e.detail['seconds'] === 'number' ? e.detail['seconds'] : null;
  }

  protected clear(): void {
    for (const f of [this.username, this.action, this.status, this.store, this.from, this.to, this.search]) f.set('');
  }

  protected async purge(): Promise<void> {
    const before = this.purgeBefore();
    if (!before || !confirm(`Delete every event from before ${formatDate(before, 'd MMMM y', 'en-US')}? This cannot be undone.`)) return;
    this.busy.set(true);
    try {
      const r = await firstValueFrom(this.http.delete<{ deleted: number }>('/api/admin/logs', { params: { before } }));
      this.message.set({ text: `${r.deleted} events deleted.` });
      this.logs.reload();
      this.stats.reload();
    } catch (e) {
      this.message.set({ text: errorText(e), bad: true });
    } finally {
      this.busy.set(false);
    }
  }
}
