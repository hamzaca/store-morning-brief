import { DatePipe } from '@angular/common';
import { HttpClient, httpResource } from '@angular/common/http';
import { Component, computed, inject, input, linkedSignal, signal } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { Router, RouterLink } from '@angular/router';
import { firstValueFrom } from 'rxjs';
import { Action, Brief, Meta, StoreRow, StoredBrief, errorText, isMissing, label } from './api';
import { RunPanel } from './run-panel';

const OWNERS = ['store_manager', 'sport_leader', 'logistics', 'cashier_team'];   // the owners the writer agent may name
const MAX_ACTIONS = 6;                                                            // same limit as the API
const blank = (): Action => ({ priority: 0, issue_type: 'other', sku: null, action: '', why: '', owner: OWNERS[0], evidence: {} });

/** Where an admin decides what each store reads on a given day: generate, edit, publish. */
@Component({
  selector: 'app-admin',
  imports: [FormsModule, RouterLink, DatePipe, RunPanel],
  templateUrl: './admin.html',
  styleUrl: './admin.css',
})
export class AdminPage {
  // query string, bound by the router
  readonly store = input<string>();
  readonly date = input<string>();

  private readonly http = inject(HttpClient);
  private readonly router = inject(Router);

  protected readonly meta = httpResource<Meta>(() => '/api/meta');
  protected readonly metaV = computed(() => (this.meta.hasValue() ? this.meta.value() : undefined));
  protected readonly day = computed(() => this.date() ?? this.metaV()?.dates.max);

  protected readonly list = httpResource<StoreRow[]>(() =>
    this.day() ? { url: '/api/briefs', params: { date: this.day()! } } : undefined);
  protected readonly rows = computed(() => (this.list.hasValue() ? this.list.value() : []));
  protected readonly published = computed(() => this.rows().filter((r) => r.brief?.published).length);
  protected readonly storeName = computed(() => this.metaV()?.stores.find((s) => s.store_id === this.store())?.name);

  private readonly url = computed(() => `/api/briefs/${this.store()}/${this.day()}`);
  protected readonly current = httpResource<StoredBrief>(() => (this.store() && this.day() ? this.url() : undefined));
  protected readonly saved = computed(() => (this.current.hasValue() ? this.current.value() : undefined));
  /** The text being edited. It restarts from the saved brief whenever that changes. */
  protected readonly draft = linkedSignal<Brief | null>(() => {
    const s = this.saved();
    return s ? structuredClone(s.brief) : null;
  });
  protected readonly valid = computed(() => {
    const d = this.draft();
    return !!d && !!d.headline.trim() && d.actions.length > 0 && d.actions.every((a) => a.action.trim() && a.why.trim());
  });

  protected readonly routing = signal('tiered');
  protected readonly busy = signal<'' | 'generate' | 'save'>('');
  /** Feedback on the last action. It belongs to one store-day, so it clears when the selection changes. */
  protected readonly message = linkedSignal<{ text: string; bad?: boolean } | null>(() => {
    this.store();
    this.day();
    return null;
  });

  protected readonly owners = OWNERS;
  protected readonly max = MAX_ACTIONS;
  protected readonly alone = { standalone: true };
  protected readonly label = label;
  protected readonly errorText = errorText;
  protected readonly isMissing = isMissing;

  protected status(b: { published: boolean } | null | undefined): 'none' | 'draft' | 'published' {
    return !b ? 'none' : b.published ? 'published' : 'draft';
  }

  protected statusText(b: { published: boolean } | null | undefined): string {
    return { none: 'Not written', draft: 'Draft', published: 'Published' }[this.status(b)];
  }

  protected goToDay(date: string): void {
    if (date) this.router.navigate([], { queryParams: { date }, queryParamsHandling: 'merge' });
  }

  // -- editing: every change makes a new object, so the signal notices it ------
  protected setHeadline(headline: string): void {
    this.draft.update((d) => d && { ...d, headline });
  }

  protected patch(i: number, change: Partial<Action>): void {
    this.draft.update((d) => d && { ...d, actions: d.actions.map((a, j) => (j === i ? { ...a, ...change } : a)) });
  }

  protected move(i: number, by: -1 | 1): void {
    this.draft.update((d) => {
      if (!d) return d;
      const actions = [...d.actions];
      [actions[i], actions[i + by]] = [actions[i + by], actions[i]];
      return { ...d, actions };
    });
  }

  protected remove(i: number): void {
    this.draft.update((d) => d && { ...d, actions: d.actions.filter((_, j) => j !== i) });
  }

  protected add(): void {
    this.draft.update((d) => d && { ...d, actions: [...d.actions, blank()] });
  }

  protected startBlank(): void {
    this.draft.set({ headline: '', actions: [blank()] });
  }

  // -- talking to the server ---------------------------------------------------
  protected generate(): Promise<void> {
    return this.send('generate', this.http.post<StoredBrief>(`${this.url()}/generate`, { routing: this.routing() }),
      'The agents wrote a draft. Review it, then publish.');
  }

  protected save(published: boolean): Promise<void> {
    return this.send('save', this.http.put<StoredBrief>(this.url(), { brief: this.draft(), published }),
      published ? 'Published. The store can read it now.' : 'Saved as a draft. The store cannot read it.');
  }

  private async send(kind: 'generate' | 'save', request: ReturnType<HttpClient['post']>, done: string): Promise<void> {
    this.busy.set(kind);
    this.message.set(null);
    try {
      this.current.set((await firstValueFrom(request)) as StoredBrief);
      this.list.reload();
      this.message.set({ text: done });
    } catch (e) {
      this.message.set({ text: errorText(e), bad: true });
    } finally {
      this.busy.set('');
    }
  }
}
