import { Routes } from '@angular/router';
import { ActivityPage } from './activity';
import { AdminPage, leaveAdmin } from './admin';
import { BenchPage } from './bench';
import { BriefPage } from './brief';
import { LoginPage } from './login';
import { ModelsPage, leaveModels } from './models';
import { adminOnly, signedIn } from './session';
import { UsagePage } from './usage';

export const routes: Routes = [
  { path: 'login', component: LoginPage, title: 'Sign in - Store Morning Brief' },
  { path: '', component: BriefPage, canActivate: [signedIn], title: 'Store Morning Brief' },
  { path: 'admin', component: AdminPage, canActivate: [signedIn, adminOnly], canDeactivate: [leaveAdmin],
    // the store and day live in the query string: ask before an unsaved draft is replaced by another one
    runGuardsAndResolvers: 'paramsOrQueryParamsChange', title: 'Manage briefs - Store Morning Brief' },
  { path: 'bench', component: BenchPage, canActivate: [signedIn, adminOnly], title: 'Benchmark - Store Morning Brief' },
  { path: 'usage', component: UsagePage, canActivate: [signedIn, adminOnly], title: 'Usage and cost - Store Morning Brief' },
  { path: 'models', component: ModelsPage, canActivate: [signedIn, adminOnly], canDeactivate: [leaveModels], title: 'Models - Store Morning Brief' },
  { path: 'activity', component: ActivityPage, canActivate: [signedIn, adminOnly], title: 'Activity - Store Morning Brief' },
  { path: '**', redirectTo: '' },
];
