import { Routes } from '@angular/router';
import { AdminPage, leaveAdmin } from './admin';
import { BenchPage } from './bench';
import { BriefPage } from './brief';
import { LoginPage } from './login';
import { adminOnly, signedIn } from './session';

export const routes: Routes = [
  { path: 'login', component: LoginPage, title: 'Sign in - Store Morning Brief' },
  { path: '', component: BriefPage, canActivate: [signedIn], title: 'Store Morning Brief' },
  { path: 'admin', component: AdminPage, canActivate: [signedIn, adminOnly], canDeactivate: [leaveAdmin],
    // the store and day live in the query string: ask before an unsaved draft is replaced by another one
    runGuardsAndResolvers: 'paramsOrQueryParamsChange', title: 'Manage briefs - Store Morning Brief' },
  { path: 'bench', component: BenchPage, canActivate: [signedIn, adminOnly], title: 'Benchmark - Store Morning Brief' },
  { path: '**', redirectTo: '' },
];
