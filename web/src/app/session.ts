import { HttpClient, HttpInterceptorFn } from '@angular/common/http';
import { Injectable, inject, signal } from '@angular/core';
import { CanActivateFn, Router } from '@angular/router';
import { firstValueFrom, tap } from 'rxjs';
import { User } from './api';

@Injectable({ providedIn: 'root' })
export class Session {
  private readonly http = inject(HttpClient);
  readonly user = signal<User | null>(null);

  /** Ask the server who the session cookie belongs to. Runs once, before the first route. */
  load(): Promise<void> {
    return firstValueFrom(this.http.get<User>('/api/me')).then((u) => this.user.set(u), () => this.user.set(null));
  }

  async login(username: string, password: string): Promise<User> {
    const u = await firstValueFrom(this.http.post<User>('/api/login', { username, password }));
    this.user.set(u);
    return u;
  }

  async logout(): Promise<void> {
    await firstValueFrom(this.http.post('/api/logout', {})).catch(() => undefined);
    this.user.set(null);
  }
}

// These guards only decide what to show. The API enforces the same rules on every request.
export const signedIn: CanActivateFn = () => (inject(Session).user() ? true : inject(Router).parseUrl('/login'));
export const adminOnly: CanActivateFn = () => (inject(Session).user()?.role === 'admin' ? true : inject(Router).parseUrl('/'));

/** A session that expired mid-visit sends the user back to the sign-in page. */
export const signOutOn401: HttpInterceptorFn = (req, next) => {
  const session = inject(Session);
  const router = inject(Router);
  return next(req).pipe(tap({
    error: (e) => {
      if (e.status === 401 && session.user()) {
        session.user.set(null);
        router.navigateByUrl('/login');
      }
    },
  }));
};
