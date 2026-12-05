/*
 * test_sky.h - build small in-memory sky models (clus_source_t) for tests,
 * without going through sky model files.
 *
 * Conventions (from predict.c / readsky.c):
 *  - ll, mm: direction cosines; nn stores n-1
 *  - sI..sV: flux at the data frequency, sI0..sV0 + f0 + spec_idx*: spectrum
 *  - u,v,w passed to prediction are in seconds (metres/c): the code
 *    multiplies them by the frequency
 */
#ifndef SC_TEST_SKY_H
#define SC_TEST_SKY_H

#include <Dirac_radio.h>

#include "test_util.h"

typedef struct {
  double l, m;            /* direction cosines */
  double fI, fQ, fU, fV;  /* flux at f0 */
  double f0;              /* reference frequency */
  double si0, si1, si2;   /* spectral terms in ln(f/f0) */
  int stype;              /* STYPE_POINT, STYPE_GAUSSIAN, ... */
  double eX, eY, eP;      /* extent parameters (meaning depends on stype) */
} test_source_t;

static double
tsky_flux(double S0, double f, const test_source_t *s) {
  if (S0 == 0.0) return 0.0;
  double x = log(f / s->f0);
  double e = s->si0 * x + s->si1 * x * x + s->si2 * x * x * x;
  return S0 > 0 ? S0 * exp(e) : -(-S0) * exp(e);
}

/* fill one cluster with ns sources; fluxes sI..sV evaluated at freq */
static void
tsky_cluster(clus_source_t *c, int id, int nchunk, const test_source_t *src, int ns, double freq) {
  int k;
  memset(c, 0, sizeof(*c));
  c->id = id;
  c->nchunk = nchunk;
  c->N = ns;
#define TSKY_ALLOC(f) c->f = tu_calloc((size_t)ns, sizeof(*c->f))
  TSKY_ALLOC(ll); TSKY_ALLOC(mm); TSKY_ALLOC(nn);
  TSKY_ALLOC(sI); TSKY_ALLOC(sQ); TSKY_ALLOC(sU); TSKY_ALLOC(sV);
  TSKY_ALLOC(sI0); TSKY_ALLOC(sQ0); TSKY_ALLOC(sU0); TSKY_ALLOC(sV0);
  TSKY_ALLOC(f0); TSKY_ALLOC(spec_idx); TSKY_ALLOC(spec_idx1); TSKY_ALLOC(spec_idx2);
  TSKY_ALLOC(ra); TSKY_ALLOC(dec); TSKY_ALLOC(stype); TSKY_ALLOC(ex);
#undef TSKY_ALLOC
  c->p = tu_calloc((size_t)nchunk, sizeof(int));
  for (k = 0; k < ns; k++) {
    const test_source_t *s = &src[k];
    c->ll[k] = s->l;
    c->mm[k] = s->m;
    c->nn[k] = sqrt(1.0 - s->l * s->l - s->m * s->m) - 1.0;
    c->sI0[k] = s->fI;
    c->sQ0[k] = s->fQ;
    c->sU0[k] = s->fU;
    c->sV0[k] = s->fV;
    c->f0[k] = s->f0 > 0 ? s->f0 : freq;
    c->spec_idx[k] = s->si0;
    c->spec_idx1[k] = s->si1;
    c->spec_idx2[k] = s->si2;
    test_source_t t = *s;
    t.f0 = c->f0[k];
    c->sI[k] = tsky_flux(s->fI, freq, &t);
    c->sQ[k] = tsky_flux(s->fQ, freq, &t);
    c->sU[k] = tsky_flux(s->fU, freq, &t);
    c->sV[k] = tsky_flux(s->fV, freq, &t);
    c->stype[k] = (unsigned char)s->stype;
    if (s->stype == STYPE_GAUSSIAN) {
      exinfo_gaussian *g = tu_calloc(1, sizeof(*g));
      g->eX = s->eX;
      g->eY = s->eY;
      g->eP = s->eP;
      g->cxi = g->cphi = 1.0; /* no projection */
      g->use_projection = 0;
      c->ex[k] = g;
    } else if (s->stype == STYPE_DISK) {
      exinfo_disk *d = tu_calloc(1, sizeof(*d));
      d->eX = s->eX;
      d->cxi = d->cphi = 1.0;
      c->ex[k] = d;
    } else if (s->stype == STYPE_RING) {
      exinfo_ring *d = tu_calloc(1, sizeof(*d));
      d->eX = s->eX;
      d->cxi = d->cphi = 1.0;
      c->ex[k] = d;
    }
  }
}

static void
tsky_free(clus_source_t *c, int M) {
  int i, k;
  for (i = 0; i < M; i++) {
    for (k = 0; k < c[i].N; k++) free(c[i].ex[k]);
    free(c[i].ll); free(c[i].mm); free(c[i].nn);
    free(c[i].sI); free(c[i].sQ); free(c[i].sU); free(c[i].sV);
    free(c[i].sI0); free(c[i].sQ0); free(c[i].sU0); free(c[i].sV0);
    free(c[i].f0); free(c[i].spec_idx); free(c[i].spec_idx1); free(c[i].spec_idx2);
    free(c[i].ra); free(c[i].dec); free(c[i].stype); free(c[i].ex); free(c[i].p);
  }
}

/* expected coherency [XX,XY,YX,YY] of one source with total visibility
   factor K (phase x shape): XX=I+Q, XY=U+iV, YX=U-iV, YY=I-Q */
static void
tsky_coherency(double sI, double sQ, double sU, double sV, complex double K, complex double C[4]) {
  C[0] = K * (sI + sQ);
  C[1] = K * (sU + _Complex_I * sV);
  C[2] = K * (sU - _Complex_I * sV);
  C[3] = K * (sI - sQ);
}

/* geometric phase factor exp(+2 pi i f (u l + v m + w (n-1))), u,v,w in s */
static complex double
tsky_phase(double u, double v, double w, double l, double m, double f) {
  double n1 = sqrt(1.0 - l * l - m * m) - 1.0;
  return cexp(2.0 * M_PI * _Complex_I * f * (u * l + v * m + w * n1));
}

#endif /* SC_TEST_SKY_H */
