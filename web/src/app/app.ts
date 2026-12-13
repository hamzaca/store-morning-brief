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
            <a routerLink="/admin" routerLinkActive="on" ariaCurrentWhenActive="page">Manage briefs</a>
            <a routerLink="/" routerLinkActive="on" ariaCurrentWhenActive="page" [routerLinkActiveOptions]="pathOnly">Store view</a>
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
    await this.session.logout();
    this.router.navigateByUrl('/login');
  }
}
