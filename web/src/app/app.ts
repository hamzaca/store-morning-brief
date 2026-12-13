import { Component, inject } from '@angular/core';
import { Router, RouterLink, RouterLinkActive, RouterOutlet } from '@angular/router';
import { Session } from './session';

@Component({
  selector: 'app-root',
  imports: [RouterOutlet, RouterLink, RouterLinkActive],
  template: `
    @if (session.user(); as u) {
      <header class="band">
        <a class="brand" routerLink="/">Store Morning Brief</a>
        @if (u.role === 'admin') {
          <nav aria-label="Main">
            <a routerLink="/admin" queryParamsHandling="preserve" routerLinkActive="on" ariaCurrentWhenActive="page">Manage briefs</a>
            <a routerLink="/" queryParamsHandling="preserve" routerLinkActive="on" ariaCurrentWhenActive="page" [routerLinkActiveOptions]="pathOnly">Store view</a>
            <a routerLink="/usage" routerLinkActive="on" ariaCurrentWhenActive="page">Usage</a>
            <a routerLink="/models" routerLinkActive="on" ariaCurrentWhenActive="page">Models</a>
            <a routerLink="/activity" routerLinkActive="on" ariaCurrentWhenActive="page">Activity</a>
            <a routerLink="/bench" routerLinkActive="on" ariaCurrentWhenActive="page">Benchmark</a>
          </nav>
        }
        <div class="who">
          <span>{{ u.username }}, {{ u.role === 'admin' ? 'admin' : 'store ' + u.store_id }}</span>
          <button class="btn quiet small" type="button" (click)="signOut()">Sign out</button>
        </div>
      </header>
    }
    <main><router-outlet /></main>
  `,
})
export class App {
  protected readonly session = inject(Session);
  private readonly router = inject(Router);
  // the store view keeps its store and day in the query string: still the same tab
  protected readonly pathOnly = { paths: 'exact', queryParams: 'ignored', matrixParams: 'ignored', fragment: 'ignored' } as const;

  protected async signOut(): Promise<void> {
    // leave first: an unsaved draft may ask to stay
    if (await this.router.navigateByUrl('/login')) await this.session.logout();
  }
}
