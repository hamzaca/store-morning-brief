import { Component, inject, signal } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { Router } from '@angular/router';
import { errorText } from './api';
import { Session } from './session';

@Component({
  selector: 'app-login',
  imports: [FormsModule],
  template: `
    <div class="login">
      <h1>Store Morning Brief</h1>
      <p class="sub">What to do before the doors open, store by store.</p>
      <form (ngSubmit)="signIn()">
        <label>User name <input name="username" [(ngModel)]="username" autocomplete="username" required autofocus /></label>
        <label>Password <input name="password" type="password" [(ngModel)]="password" autocomplete="current-password" required /></label>
        <button class="btn" type="submit" [disabled]="busy()">Sign in</button>
        <p class="problem" role="alert">{{ problem() }}</p>
      </form>
      <p class="sub hint">No account yet? An admin creates one with <code>storebrief add-user</code>.</p>
    </div>
  `,
  styles: `
    .login { max-width: 27rem; margin: 8vh auto 0; }
    .sub { margin-top: 0.75rem; }
    code { white-space: nowrap; }
    form { display: grid; gap: 1rem; margin-top: 2rem; }
    .problem { color: var(--critical); font-weight: 600; min-height: 1.5rem; }
    .hint { font-size: 0.9rem; }
  `,
})
export class LoginPage {
  private readonly session = inject(Session);
  private readonly router = inject(Router);
  protected readonly username = signal('');
  protected readonly password = signal('');
  protected readonly busy = signal(false);
  protected readonly problem = signal('');

  protected async signIn(): Promise<void> {
    if (!this.username().trim() || !this.password()) {
      this.problem.set('Enter your user name and password.');
      return;
    }
    this.busy.set(true);
    this.problem.set('');
    try {
      const u = await this.session.login(this.username(), this.password());
      await this.router.navigateByUrl(u.role === 'admin' ? '/admin' : '/');
    } catch (e) {
      this.problem.set(errorText(e));
    } finally {
      this.busy.set(false);
    }
  }
}
