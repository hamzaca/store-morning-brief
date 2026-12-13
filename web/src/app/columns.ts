import { Component, computed, input, signal } from '@angular/core';

export interface Point { label: string; value: number; text: string }

/** One series over time as thin columns. Hovering or focusing a column reads its value out above the plot. */
@Component({
  selector: 'app-columns',
  template: `
    <p class="readout" aria-hidden="true">{{ shown() }}</p>
    <div class="plot" role="img" [attr.aria-label]="summary()" (mouseleave)="at.set(-1)">
      @for (p of points(); track p.label; let i = $index) {
        <span class="slot" [class.on]="at() === i" (mouseenter)="at.set(i)">
          <span class="col" [style.height.%]="max() ? (p.value / max()) * 100 : 0" [class.none]="!p.value"></span>
        </span>
      }
    </div>
    <p class="ends" aria-hidden="true"><span>{{ points()[0]?.label }}</span><span>{{ points().at(-1)?.label }}</span></p>
  `,
  styles: `
    :host { display: block; max-width: 44rem; }
    .readout { min-height: 1.5rem; font-size: 0.9rem; color: var(--ink-2); font-variant-numeric: tabular-nums; }
    .plot { display: flex; align-items: stretch; height: 7.5rem; border-bottom: 1px solid var(--edge); }
    /* the slot is the hit target: full height, wider than the mark */
    .slot { flex: 1; display: flex; align-items: flex-end; justify-content: center; padding: 0 1px; min-width: 0; }
    .col { width: 100%; max-width: 1.5rem; min-height: 2px; background: var(--pitch-mid); border-radius: 4px 4px 0 0; }
    .col.none { background: var(--line); min-height: 1px; }
    .slot.on { background: #e7eee9; }
    .slot.on .col { background: var(--pitch); }
    .ends { display: flex; justify-content: space-between; font-size: 0.8rem; color: var(--ink-2); padding-top: 0.25rem; }
  `,
})
export class Columns {
  readonly points = input.required<Point[]>();
  /** What the plot shows, for the readout when nothing is hovered and for screen readers. */
  readonly caption = input.required<string>();
  protected readonly at = signal(-1);
  protected readonly max = computed(() => Math.max(0, ...this.points().map((p) => p.value)));
  protected readonly shown = computed(() => {
    const p = this.points()[this.at()];
    return p ? `${p.label}: ${p.text}` : this.caption();
  });
  protected readonly summary = computed(() => {
    const top = [...this.points()].sort((a, b) => b.value - a.value)[0];
    return top?.value ? `${this.caption()} Highest: ${top.label}, ${top.text}.` : `${this.caption()} Nothing in this period.`;
  });
}
