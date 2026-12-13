import { DatePipe } from '@angular/common';
import { HttpClient, httpResource } from '@angular/common/http';
import { Component, ElementRef, HostListener, afterNextRender, computed, effect, inject, input, linkedSignal, signal, untracked, Injector } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { CanDeactivateFn, Router, RouterLink } from '@angular/router';
import { firstValueFrom } from 'rxjs';
import { Action, Brief, Meta, StoreRow, StoredBrief, errorText, isConflict, isMissing, label } from './api';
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
  private readonly host = inject<ElementRef<HTMLElement>>(ElementRef);
  private readonly injector = inject(Injector);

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
  /** The draft differs from what is saved: leaving or regenerating would lose it. */
  readonly dirty = computed(() => {
    const d = this.draft();
    return !!d && JSON.stringify(d) !== JSON.stringify(this.saved()?.brief);
  });
  /** After a save, the next store (in list order, wrapping) that has no published brief yet. */
  protected readonly next = computed(() => {
    const rows = this.rows();
    const at = rows.findIndex((r) => r.store_id === this.store());
    return [...rows.slice(at + 1), ...rows.slice(0, at)].find((r) => !r.brief?.published);
  });
  protected readonly valid = computed(() => {
    const d = this.draft();
    return !!d && !!d.headline.trim() && d.actions.length > 0 && d.actions.every((a) => a.action.trim() && a.why.trim());
  });

  /** Starts on the routing set as default on the Models page. */
  protected readonly routing = linkedSignal(() => this.metaV()?.default_routing ?? 'tiered');
  protected readonly busy = signal<'' | 'generate' | 'save'>('');
  /** Feedback on the last action. It belongs to one store-day, so it clears when the selection changes. */
  protected readonly message = linkedSignal<{ text: string; bad?: boolean; saved?: boolean; conflict?: boolean } | null>(() => {
    this.store();
    this.day();
    return null;
  });

  constructor() {
    // picking a store brings its editor into view: on a phone it sits below the list of stores
    effect(() => {
      if (this.store()) untracked(() => this.focusTitle());
    });
  }

  protected readonly owners = OWNERS;
  protected readonly max = MAX_ACTIONS;
  protected readonly alone = { standalone: true };
  protected readonly label = label;
  protected readonly errorText = errorText;
  protected readonly isMissing = isMissing;

  /** Asked by the route guard before the store or day changes, and before leaving the page. */
  canLeave(): boolean {
    return !this.dirty() || confirm('Your changes to this brief are not saved. Leave without saving them?');
  }

  @HostListener('window:beforeunload', ['$event'])
  protected onUnload(e: BeforeUnloadEvent): void {
    if (this.dirty()) e.preventDefault();
  }

  private focusTitle(): void {
    afterNextRender(() => this.host.nativeElement.querySelector<HTMLElement>('#editing')?.focus(), { injector: this.injector });
  }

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
    // rows are tracked by position, so focus would stay behind: follow the action to its new place
    const to = i + by;
    afterNextRender(() => {
      const tools = this.host.nativeElement.querySelectorAll('.actions > li .tools')[to];
      const same = tools?.querySelector<HTMLButtonElement>(`[data-move="${by}"]`);
      (same && !same.disabled ? same : tools?.querySelector<HTMLButtonElement>(`[data-move="${-by}"]`))?.focus();
    }, { injector: this.injector });
    this.message.set({ text: `Moved to priority ${to + 1}.` });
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
    const name = this.storeName();
    const why = this.saved()?.published ? `This takes ${name}'s published brief off the store's screen and writes a new draft.`
      : this.dirty() ? 'This replaces your unsaved changes with a new draft.' : '';
    if (why && !confirm(`${why} Generate again?`)) return Promise.resolve();
    return this.send('generate', this.http.post<StoredBrief>(`${this.url()}/generate`, { routing: this.routing() }),
      'The agents wrote a draft. Review it, then publish.');
  }

  protected save(published: boolean): Promise<void> {
    if (!published && this.saved()?.published
        && !confirm(`Unpublish? ${this.storeName()} will no longer see this brief.`)) return Promise.resolve();
    // updated_at says which version this text was written over: the server refuses the save if it is no longer the latest
    return this.send('save', this.http.put<StoredBrief>(this.url(), { brief: this.numbered(), published, updated_at: this.saved()?.updated_at ?? null }),
      published ? 'Published. The store can read it now.' : 'Saved as a draft. The store cannot read it.');
  }

  /** After a refused save: keep this text and put it over the other person's version, as a draft to review. */
  protected async overwrite(): Promise<void> {
    if (!confirm('Replace the other version with your text? It is saved as a draft, so you can review it before publishing.')) return;
    const latest = await firstValueFrom(this.http.get<StoredBrief>(this.url())).catch(() => null);
    await this.send('save', this.http.put<StoredBrief>(this.url(), { brief: this.numbered(), published: false, updated_at: latest?.updated_at ?? null }),
      'Your text replaced the other version. It is a draft: review it, then publish.');
  }

  /** After a refused save: drop this text and show what the other person saved. */
  protected loadTheirs(): void {
    this.message.set(null);
    this.current.reload();
    this.list.reload();
  }

  /** Priority is the position in the list: added and moved actions would otherwise keep a stale (or 0) number. */
  private numbered(): Brief | null {
    const d = this.draft();
    return d && { ...d, actions: d.actions.map((a, i) => ({ ...a, priority: i + 1 })) };
  }

  private async send(kind: 'generate' | 'save', request: ReturnType<HttpClient['post']>, done: string): Promise<void> {
    this.busy.set(kind);
    this.message.set(null);
    try {
      this.current.set((await firstValueFrom(request)) as StoredBrief);
      this.list.reload();
      this.message.set({ text: done, saved: kind === 'save' });
    } catch (e) {
      this.message.set({ text: errorText(e), bad: true, conflict: isConflict(e) });
    } finally {
      this.busy.set('');
      this.focusTitle();   // the button that was pressed was disabled while busy, so focus had fallen to the page
    }
  }
}

export const leaveAdmin: CanDeactivateFn<AdminPage> = (page) => page.canLeave();
