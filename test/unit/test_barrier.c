/*
 * test_barrier.c - thread barrier, src/lib/Dirac/barrier.c
 *
 * barrier.c is only built into libdirac when HAVE_CUDA is on; for CPU builds
 * the test compiles the source directly (see CMakeLists.txt).
 *
 * Properties checked:
 *  - nobody leaves round r before everybody has entered round r
 *  - the barrier is reusable (many rounds back to back, no lost wake-ups)
 *  - a barrier for fewer than 2 threads never blocks
 *  - the pipeline pattern used by the solvers (gate1 / work / gate2) works
 */
#include <Dirac.h>
#include <pthread.h>

#include "sc_test.h"
#include "test_util.h"

#define NROUNDS 2000

/* counters are protected by a mutex (C99, no stdatomic) */
typedef struct {
  pthread_mutex_t lock;
  int *arrived; /* arrived[r]: threads that entered round r */
  int violations;
} shared_t;

typedef struct {
  th_barrier *b;
  shared_t *sh;
  int nthreads;
  int rounds;
} worker_t;

static void *
worker(void *arg) {
  worker_t *w = (worker_t *)arg;
  int r;
  for (r = 0; r < w->rounds; r++) {
    pthread_mutex_lock(&w->sh->lock);
    w->sh->arrived[r]++;
    pthread_mutex_unlock(&w->sh->lock);
    sync_barrier(w->b);
    /* everybody must have arrived for this round */
    pthread_mutex_lock(&w->sh->lock);
    if (w->sh->arrived[r] != w->nthreads) w->sh->violations++;
    pthread_mutex_unlock(&w->sh->lock);
  }
  return NULL;
}

static void
run_rounds(int nthreads, int rounds) {
  th_barrier b;
  pthread_t *th = tu_calloc(nthreads, sizeof(pthread_t));
  worker_t *w = tu_calloc(nthreads, sizeof(worker_t));
  shared_t sh;
  int k, bad = 0;
  pthread_mutex_init(&sh.lock, NULL);
  sh.arrived = tu_calloc(rounds, sizeof(int));
  sh.violations = 0;
  init_th_barrier(&b, nthreads);
  for (k = 0; k < nthreads; k++) {
    w[k].b = &b;
    w[k].sh = &sh;
    w[k].nthreads = nthreads;
    w[k].rounds = rounds;
    REQUIRE(pthread_create(&th[k], NULL, worker, &w[k]) == 0);
  }
  for (k = 0; k < nthreads; k++) pthread_join(th[k], NULL);
  CHECK_EQ_INT(sh.violations, 0);
  for (k = 0; k < rounds; k++) bad += (sh.arrived[k] != nthreads);
  CHECK_EQ_INT(bad, 0);
  destroy_th_barrier(&b);
  pthread_mutex_destroy(&sh.lock);
  free(sh.arrived);
  free(w);
  free(th);
}

static void
test_two_threads_many_rounds(void) {
  run_rounds(2, NROUNDS);
}

static void
test_eight_threads_many_rounds(void) {
  run_rounds(8, NROUNDS / 4);
}

static void
test_single_thread_does_not_block(void) {
  th_barrier b;
  int k;
  init_th_barrier(&b, 1);
  for (k = 0; k < 10; k++) sync_barrier(&b);
  destroy_th_barrier(&b);
  init_th_barrier(&b, 0);
  sync_barrier(&b);
  destroy_th_barrier(&b);
  CHECK(1);
}

static void
test_destroy_resets_counts(void) {
  th_barrier b;
  init_th_barrier(&b, 3);
  CHECK_EQ_INT(b.nthreads, 3);
  CHECK_EQ_INT(b.tcount, 0);
  destroy_th_barrier(&b);
  CHECK_EQ_INT(b.nthreads, 0);
  CHECK_EQ_INT(b.tcount, 0);
}

/* master + 2 slaves, gate1 / slave work / gate2, as in the solver pipelines */
typedef struct {
  th_barrier gate1, gate2;
  int status; /* 0 work, 1 quit */
  int input;
  int out[2];
} pipe_t;

typedef struct {
  pipe_t *p;
  int tid;
} slave_t;

static void *
slave(void *arg) {
  slave_t *s = (slave_t *)arg;
  pipe_t *p = s->p;
  for (;;) {
    sync_barrier(&p->gate1);
    if (p->status) break;
    p->out[s->tid] = p->input * (s->tid + 2);
    sync_barrier(&p->gate2);
  }
  return NULL;
}

static void
test_master_slave_pipeline(void) {
  pipe_t p;
  slave_t s[2];
  pthread_t th[2];
  int k, round, bad = 0;
  memset(&p, 0, sizeof(p));
  init_th_barrier(&p.gate1, 3);
  init_th_barrier(&p.gate2, 3);
  for (k = 0; k < 2; k++) {
    s[k].p = &p;
    s[k].tid = k;
    REQUIRE(pthread_create(&th[k], NULL, slave, &s[k]) == 0);
  }
  for (round = 1; round <= 500; round++) {
    p.input = round;
    p.out[0] = p.out[1] = -1;
    sync_barrier(&p.gate1);
    sync_barrier(&p.gate2);
    if (p.out[0] != 2 * round || p.out[1] != 3 * round) bad++;
  }
  p.status = 1;
  sync_barrier(&p.gate1);
  for (k = 0; k < 2; k++) pthread_join(th[k], NULL);
  CHECK_EQ_INT(bad, 0);
  destroy_th_barrier(&p.gate1);
  destroy_th_barrier(&p.gate2);
}

SC_TEST_LIST = {
  SC_TEST(test_two_threads_many_rounds),
  SC_TEST(test_eight_threads_many_rounds),
  SC_TEST(test_single_thread_does_not_block),
  SC_TEST(test_destroy_resets_counts),
  SC_TEST(test_master_slave_pipeline),
  SC_TEST_END
};

SC_TEST_MAIN()
