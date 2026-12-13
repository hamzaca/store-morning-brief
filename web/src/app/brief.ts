import { DatePipe, DecimalPipe, PercentPipe } from '@angular/common';
import { httpResource } from '@angular/common/http';
import { Component, computed, inject, input } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { Router, RouterLink } from '@angular/router';
import { Meta, StoreData, StoredBrief, errorText, isMissing, label, show } from './api';
import { Session } from './session';

/** What a store reads in the morning: the published brief, next to the store's own numbers. */
@Component({
  selector: 'app-brief',
  imports: [FormsModule, RouterLink, DatePipe, DecimalPipe, PercentPipe],
  templateUrl: './brief.html',
  styleUrl: './brief.css',
})
export class BriefPage {
  // query string, bound by the router
  readonly store = input<string>();
  readonly date = input<string>();

  private readonly router = inject(Router);
  protected readonly isAdmin = inject(Session).user()?.role === 'admin';
  protected readonly meta = httpResource<Meta>(() => '/api/meta');
  protected readonly metaV = computed(() => (this.meta.hasValue() ? this.meta.value() : undefined));
  protected readonly storeId = computed(() => this.store() ?? this.metaV()?.stores[0]?.store_id);
  protected readonly day = computed(() => this.date() ?? this.metaV()?.dates.max);
  protected readonly storeName = computed(() => this.metaV()?.stores.find((s) => s.store_id === this.storeId())?.name);

  protected readonly brief = httpResource<StoredBrief>(() =>
    this.storeId() && this.day() ? `/api/briefs/${this.storeId()}/${this.day()}` : undefined);
  protected readonly briefV = computed(() => (this.brief.hasValue() ? this.brief.value() : undefined));
  protected readonly data = httpResource<StoreData>(() =>
    this.storeId() && this.day() ? { url: `/api/stores/${this.storeId()}/data`, params: { date: this.day()! } } : undefined);
  protected readonly dataV = computed(() => (this.data.hasValue() ? this.data.value() : undefined));

  protected readonly label = label;
  protected readonly show = show;
  protected readonly errorText = errorText;
  protected readonly isMissing = isMissing;
  protected readonly entries = Object.entries;

  protected go(q: { store?: string; date?: string }): void {
    if (q.store || q.date) this.router.navigate([], { queryParams: q, queryParamsHandling: 'merge' });
  }

  /** A product code from the brief, named from the store's own tables when one of them lists it. */
  protected productName(sku: string): string {
    const d = this.dataV();
    return [...(d?.sales_vs_forecast ?? []), ...(d?.low_stock ?? []), ...(d?.promos ?? [])].find((r) => r.sku === sku)?.name ?? '';
  }

  /** The neighbour able to send the most units of a product that is running out. */
  protected donor(d: StoreData, sku: string): string {
    const best = [...(d.neighbor_stock[sku] ?? [])].sort((a, b) => b.transferable_units - a.transferable_units)[0];
    return best?.transferable_units ? `${best.transferable_units} from ${best.name}` : 'None nearby';
  }
}
