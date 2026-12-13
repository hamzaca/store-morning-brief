import { CurrencyPipe, DecimalPipe } from '@angular/common';
import { HttpClient, httpResource } from '@angular/common/http';
import { Component, HostListener, computed, inject, linkedSignal, signal } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { CanDeactivateFn } from '@angular/router';
import { firstValueFrom } from 'rxjs';
import { CheckRow, ModelInfo, ModelSettings, Models, TierModel, errorText, label } from './api';

const CUSTOM = '__custom__';   // the "another model" entry of a tier's list
const ROUTING_HELP: Record<string, string> = {
  all_small: 'Every agent runs on the small tier: the cheapest briefs.',
  all_large: 'Every agent runs on the large tier: the reference for quality, and the most expensive.',
  tiered: 'Narrow agents (sales, inventory, staffing, context, critic) run on the small tier; the investigator and the writer on the large one.',
  cascade: 'Every agent starts on the small tier and moves to the large one only when its answer is invalid, or when the critic rejects the brief.',
  custom: 'You decide the tier of each agent in the table below.',
};

/** Where an admin decides which model each agent runs on, and what a brief may cost. */
@Component({
  selector: 'app-models',
  imports: [FormsModule, CurrencyPipe, DecimalPipe],
  templateUrl: './models.html',
  styles: `
    .lead { margin: 0.5rem 0 1rem; }
    h2 { margin: 2.5rem 0 0.4rem; }
    .tiers { display: grid; grid-template-columns: repeat(auto-fit, minmax(18rem, 1fr)); gap: 1rem; margin-top: 1rem; }
    fieldset { margin: 0; border: 1px solid var(--line); border-radius: 8px; background: var(--paper); padding: 0.5rem 1rem 1rem; display: grid; gap: 0.8rem; min-width: 0; align-content: start; }
    legend { font-weight: 650; padding: 0 0.4rem; }
    .prices { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 0.6rem; }
    .routing { max-width: 22rem; margin-top: 1rem; }
    table { max-width: 44rem; }
    td select { min-height: 36px; padding: 0.25rem 0.5rem; width: auto; }
    .limits { display: grid; grid-template-columns: repeat(auto-fit, minmax(14rem, 1fr)); gap: 1rem; max-width: 44rem; margin: 1rem 0; }
    .commit { display: flex; flex-wrap: wrap; align-items: center; gap: 0.75rem; margin-top: 1.5rem; padding-top: 1.25rem; border-top: 1px solid var(--line); }
    .message { min-height: 1.5rem; margin-top: 0.75rem; font-weight: 600; color: var(--good); }
    .message.bad { color: var(--critical); }
    .unsaved { color: var(--warn); font-weight: 650; font-size: 0.875rem; }
    .failed { color: var(--critical); }
  `,
})
export class ModelsPage {
  private readonly http = inject(HttpClient);
  protected readonly models = httpResource<Models>(() => '/api/admin/models');
  protected readonly view = computed(() => (this.models.hasValue() ? this.models.value() : undefined));
  /** The settings being edited. They restart from the saved ones whenever those change. */
  protected readonly draft = linkedSignal<ModelSettings | null>(() => {
    const v = this.view();
    return v ? structuredClone(v.settings) : null;
  });
  readonly dirty = computed(() => !!this.draft() && JSON.stringify(this.draft()) !== JSON.stringify(this.view()?.settings));
  protected readonly busy = signal<'' | 'save' | 'check'>('');
  protected readonly message = signal<{ text: string; bad?: boolean } | null>(null);
  protected readonly checked = signal<CheckRow[] | null>(null);

  protected readonly tiers = ['small', 'large'];
  protected readonly alone = { standalone: true };
  protected readonly custom = CUSTOM;
  protected readonly help = ROUTING_HELP;
  protected readonly label = label;
  protected readonly errorText = errorText;
  protected readonly keys = Object.keys;

  canLeave(): boolean {
    return !this.dirty() || confirm('Your changes to the models are not saved. Leave without saving them?');
  }

  @HostListener('window:beforeunload', ['$event'])
  protected onUnload(e: BeforeUnloadEvent): void {
    if (this.dirty()) e.preventDefault();
  }

  // -- reading the draft ---------------------------------------------------------
  /** The entry selected in a tier's list: '' for the profile default, an alias, or CUSTOM. */
  protected choice(d: ModelSettings, tier: string): string {
    const t = d.tiers[tier];
    return !t ? '' : t.alias ?? CUSTOM;
  }

  /** The model a tier points at, as the draft stands. */
  protected resolved(m: Models, d: ModelSettings, tier: string): ModelInfo {
    const t = d.tiers[tier];
    const base = m.defaults[tier];
    if (!t) return base;
    if (t.alias) return m.catalogue.find((c) => c.alias === t.alias) ?? base;
    return { ...base, alias: `admin-${tier}`, model: t.model ?? '', input: t.input, output: t.output, cached_input: t.cached_input };
  }

  protected tierOf(m: Models, d: ModelSettings, role: string): string {
    return d.routing === 'custom' ? d.role_tiers[role] ?? m.routings['tiered'][role] : m.routings[d.routing]?.[role] ?? 'large';
  }

  // -- editing: every change makes a new object, so the signal notices it --------
  protected patch(change: Partial<ModelSettings>): void {
    this.draft.update((d) => d && { ...d, ...change });
    this.message.set(null);
  }

  protected choose(m: Models, tier: string, value: string): void {
    const d = this.draft();
    if (!d) return;
    const tiers = { ...d.tiers };
    if (!value) delete tiers[tier];
    else if (value !== CUSTOM) tiers[tier] = { alias: value, model: null, input: 0, output: 0, cached_input: null };
    else {
      const now = this.resolved(m, d, tier);   // start from the model in use: often only the name changes
      tiers[tier] = { alias: null, model: now.model, input: now.input, output: now.output, cached_input: now.cached_input };
    }
    this.patch({ tiers });
  }

  protected patchTier(tier: string, change: Partial<TierModel>): void {
    const d = this.draft();
    if (d?.tiers[tier]) this.patch({ tiers: { ...d.tiers, [tier]: { ...d.tiers[tier], ...change } } });
  }

  protected setRole(role: string, tier: string): void {
    const d = this.draft();
    if (d) this.patch({ role_tiers: { ...d.role_tiers, [role]: tier } });
  }

  protected reset(): void {
    const v = this.view();
    this.draft.set(v ? structuredClone(v.settings) : null);
    this.message.set(null);
  }

  // -- talking to the server -----------------------------------------------------
  protected async save(): Promise<void> {
    this.busy.set('save');
    this.message.set(null);
    try {
      this.models.set(await firstValueFrom(this.http.put<Models>('/api/admin/models', this.draft())));
      this.checked.set(null);
      this.message.set({ text: 'Saved. The next brief you generate uses these models.' });
    } catch (e) {
      this.message.set({ text: errorText(e), bad: true });
    } finally {
      this.busy.set('');
    }
  }

  protected async check(): Promise<void> {
    this.busy.set('check');
    this.message.set(null);
    try {
      const { rows } = await firstValueFrom(this.http.post<{ rows: CheckRow[] }>('/api/admin/models/check', {}));
      this.checked.set(rows);
      const bad = rows.filter((r) => !r.ok).length;
      this.message.set(bad ? { text: `${bad} of ${rows.length} tiers failed the test. See below.`, bad: true }
        : { text: 'Both tiers answered with valid JSON.' });
    } catch (e) {
      this.message.set({ text: errorText(e), bad: true });
    } finally {
      this.busy.set('');
    }
  }
}

export const leaveModels: CanDeactivateFn<ModelsPage> = (page) => page.canLeave();
