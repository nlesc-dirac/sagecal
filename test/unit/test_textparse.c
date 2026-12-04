/*
 * test_textparse.c - sky-model text helpers, src/lib/Radio/text_parse.c
 *
 * Uses fmemopen() so no files are needed.
 */
#include <Dirac_radio.h>

#include "sc_test.h"
#include "test_util.h"

static FILE *
open_str(const char *s) {
  FILE *f = fmemopen((void *)s, strlen(s), "r");
  REQUIRE(f != NULL);
  return f;
}

/* ------------------------------------------------------------ skip_lines */

static void
test_skip_lines_comments_and_blank(void) {
  FILE *f = open_str("# header\n\n# another\n\nP1 1.0\n");
  CHECK_EQ_INT(skip_lines(f), 0);
  CHECK_EQ_INT(fgetc(f), 'P'); /* stream positioned at first data char */
  fclose(f);
}

static void
test_skip_lines_no_comment(void) {
  FILE *f = open_str("abc\n");
  CHECK_EQ_INT(skip_lines(f), 0);
  CHECK_EQ_INT(fgetc(f), 'a');
  fclose(f);
}

static void
test_skip_lines_only_comments(void) {
  FILE *f = open_str("# a\n# b\n\n");
  CHECK_EQ_INT(skip_lines(f), -1);
  fclose(f);
  f = open_str("# no newline at end");
  CHECK_EQ_INT(skip_lines(f), -1);
  fclose(f);
}

static void
test_skip_restof_line(void) {
  FILE *f = open_str("rest of this line\nnext");
  CHECK_EQ_INT(skip_restof_line(f), 1);
  CHECK_EQ_INT(fgetc(f), 'n');
  fclose(f);
  f = open_str("no newline");
  CHECK_EQ_INT(skip_restof_line(f), -1);
  fclose(f);
}

/* ------------------------------------------------------ read_next_string */

static void
test_read_next_string_tokens_and_eol_flag(void) {
  FILE *f = open_str("  P1C1\t 0 12  -1.5e+01\nnext\n");
  int len = 8;
  char *buf = tu_calloc((size_t)len, 1);

  CHECK_EQ_INT(read_next_string(&buf, &len, f), 0);
  CHECK(strcmp(buf, "P1C1") == 0);
  CHECK_EQ_INT(read_next_string(&buf, &len, f), 0);
  CHECK(strcmp(buf, "0") == 0);
  CHECK_EQ_INT(read_next_string(&buf, &len, f), 0);
  CHECK(strcmp(buf, "12") == 0);
  /* last token on the line: newline reached -> returns 1 */
  CHECK_EQ_INT(read_next_string(&buf, &len, f), 1);
  CHECK(strcmp(buf, "-1.5e+01") == 0);
  CHECK_EQ_INT(read_next_string(&buf, &len, f), 1);
  CHECK(strcmp(buf, "next") == 0);
  /* EOF: empty string, returns 1 */
  CHECK_EQ_INT(read_next_string(&buf, &len, f), 1);
  CHECK(buf[0] == '\0');
  free(buf);
  fclose(f);
}

static void
test_read_next_string_dos_line_end(void) {
  FILE *f = open_str("a b\r\nc\r\n");
  int len = 4;
  char *buf = tu_calloc((size_t)len, 1);
  CHECK_EQ_INT(read_next_string(&buf, &len, f), 0);
  CHECK(strcmp(buf, "a") == 0);
  CHECK_EQ_INT(read_next_string(&buf, &len, f), 1);
  CHECK(strcmp(buf, "b") == 0);
  free(buf);
  fclose(f);
}

static void
test_read_next_string_trailing_blank_before_newline(void) {
  /* trailing blanks: token returns 0, then an empty token ends the line */
  FILE *f = open_str("x   \ny\n");
  int len = 4;
  char *buf = tu_calloc((size_t)len, 1);
  CHECK_EQ_INT(read_next_string(&buf, &len, f), 0);
  CHECK(strcmp(buf, "x") == 0);
  CHECK_EQ_INT(read_next_string(&buf, &len, f), 1);
  CHECK(buf[0] == '\0');
  CHECK_EQ_INT(read_next_string(&buf, &len, f), 1);
  CHECK(strcmp(buf, "y") == 0);
  free(buf);
  fclose(f);
}

/* tokens of every length 1..70 with initial buffers of size 1..9:
   exercises every realloc branch */
static void
test_read_next_string_grows_buffer(void) {
  char tok[80], line[96];
  int L, start;
  for (L = 1; L <= 70; L++) {
    int i;
    for (i = 0; i < L; i++) tok[i] = (char)('a' + (i % 26));
    tok[L] = '\0';
    for (start = 1; start <= 9; start++) {
      snprintf(line, sizeof(line), "%s z\n", tok);
      FILE *f = open_str(line);
      int len = start;
      char *buf = tu_calloc((size_t)len, 1);
      CHECK_EQ_INT(read_next_string(&buf, &len, f), 0);
      CHECK(strcmp(buf, tok) == 0);
      CHECK(len > L); /* room for the terminator */
      CHECK_EQ_INT(read_next_string(&buf, &len, f), 1);
      CHECK(strcmp(buf, "z") == 0);
      free(buf);
      fclose(f);
    }
  }
}

SC_TEST_LIST = {
  SC_TEST(test_skip_lines_comments_and_blank),
  SC_TEST(test_skip_lines_no_comment),
  SC_TEST(test_skip_lines_only_comments),
  SC_TEST(test_skip_restof_line),
  SC_TEST(test_read_next_string_tokens_and_eol_flag),
  SC_TEST(test_read_next_string_dos_line_end),
  SC_TEST(test_read_next_string_trailing_blank_before_newline),
  SC_TEST(test_read_next_string_grows_buffer),
  SC_TEST_END
};

SC_TEST_MAIN()
