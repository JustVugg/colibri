#include <assert.h>
#include <errno.h>
#include <stdio.h>
#include <string.h>

#include "../compat.h"
#include "../serve_codec.h"

static void binary_stream(FILE *stream)
{
#ifdef _WIN32
    assert(_setmode(_fileno(stream), _O_BINARY) != -1);
#else
    (void)stream;
#endif
}

static FILE *bytes_input(const void *data, size_t size)
{
    FILE *stream = tmpfile();
    assert(stream);
    binary_stream(stream);
    assert(fwrite(data, 1, size, stream) == size);
    rewind(stream);
    return stream;
}

static size_t read_output(FILE *stream, unsigned char *output, size_t capacity)
{
    assert(fflush(stream) == 0);
    rewind(stream);
    return fread(output, 1, capacity, stream);
}

static const ColiServeWireProfile profile = {
    .max_header_bytes = 128,
    .max_payload_bytes = 5,
    .max_tokens = 4,
    .require_exact_lf = 1,
    .require_finite_sampling = 1,
};

static int allocation_count;
static int fail_allocation;

static void *fault_alloc(size_t size)
{
    allocation_count++;
    return allocation_count == fail_allocation ? NULL : malloc(size);
}

static void test_submit_and_controls(void)
{
    static const char frame[] = "SUBMIT req-7 0 5 4 0.7 0.95\nab\ncd\n";
    FILE *input = bytes_input(frame, sizeof(frame) - 1);
    ColiServeCommand command;
    assert(coli_serve_read_command(input, &profile, &command) == COLI_SERVE_READ_OK);
    assert(command.kind == COLI_SERVE_COMMAND_SUBMIT);
    assert(strcmp(command.id, "req-7") == 0);
    assert(command.slot == 0 && command.payload_bytes == 5 && command.max_tokens == 4);
    assert(memcmp(command.payload, "ab\ncd", 5) == 0);
    assert(fgetc(input) == EOF);
    coli_serve_command_dispose(&command);
    fclose(input);

    ColiServeWireProfile extended_profile = profile;
    extended_profile.max_extension_bytes = 4;
    extended_profile.allow_extension_bytes = 1;
    extended_profile.allow_prefix_hint = 1;
    static const char extended[] = "SUBMIT req-v4 0 3 4 0 1 4 2\nabcWXYZ\n";
    input = bytes_input(extended, sizeof(extended) - 1);
    assert(coli_serve_read_command(input, &extended_profile, &command) ==
           COLI_SERVE_READ_OK);
    assert(command.payload_bytes == 3 && command.extension_bytes == 4);
    assert(command.prefix_bytes == 2);
    assert(memcmp(command.payload, "abc", 3) == 0 && command.payload[3] == 0);
    assert(memcmp(coli_serve_command_extension(&command), "WXYZ", 4) == 0);
    coli_serve_command_dispose(&command);
    fclose(input);

    static const char subnormal[] = "SUBMIT req-8 0 1 1 1e-40 0.95\nx\n";
    input = bytes_input(subnormal, sizeof(subnormal) - 1);
    assert(coli_serve_read_command(input, &profile, &command) == COLI_SERVE_READ_OK);
    assert(command.temperature > 0.0f && isfinite(command.temperature));
    assert(command.payload_bytes == 1 && command.payload[0] == 'x');
    coli_serve_command_dispose(&command);
    fclose(input);

    static const char stop[] = "STOP req-7\n";
    input = bytes_input(stop, sizeof(stop) - 1);
    assert(coli_serve_read_command(input, &profile, &command) == COLI_SERVE_READ_OK);
    assert(command.kind == COLI_SERVE_COMMAND_STOP);
    coli_serve_command_dispose(&command);
    fclose(input);

    static const char cancel[] = "CANCEL req-7\n";
    input = bytes_input(cancel, sizeof(cancel) - 1);
    assert(coli_serve_read_command(input, &profile, &command) == COLI_SERVE_READ_OK);
    assert(command.kind == COLI_SERVE_COMMAND_CANCEL);
    coli_serve_command_dispose(&command);
    fclose(input);
}

static void test_extension_combinations(void)
{
    ColiServeWireProfile extended = profile;
    extended.allow_extension_bytes = 1;
    extended.allow_prefix_hint = 1;
    extended.max_extension_bytes = 4;
    const char *frames[] = {
        "SUBMIT req 0 3 4 0 1 4 2 logprobs=2 pin=1\nabcWXYZ\nSTOP req\n",
        "SUBMIT req 0 3 4 0 1 4 2 ids=0 pin=1 logprobs=2\nabcWXYZ\nSTOP req\n",
        "SUBMIT req 0 3 4 0 1 4 2 seed=-7 pin=1 logprobs=2\nabcWXYZ\nSTOP req\n",
    };
    for (size_t i=0; i<sizeof(frames)/sizeof(*frames); i++) {
        FILE *input=bytes_input(frames[i], strlen(frames[i]));
        ColiServeCommand command;
        assert(coli_serve_read_command(input,&extended,&command)==COLI_SERVE_READ_OK);
        assert(command.pin==1 && command.logprobs==2 && command.prefix_bytes==2);
        assert(command.has_seed==(i==2) && command.seed==(i==2 ? 0xFFFFFFFFFFFFFFF9ULL : 0));
        assert(!memcmp(command.payload,"abc",3));
        assert(!memcmp(coli_serve_command_extension(&command),"WXYZ",4));
        coli_serve_command_dispose(&command);
        assert(coli_serve_read_command(input,&extended,&command)==COLI_SERVE_READ_OK);
        assert(command.kind==COLI_SERVE_COMMAND_STOP);
        coli_serve_command_dispose(&command);
        fclose(input);
    }
}

static void test_token_ids_rejected_without_losing_frame_boundary(void)
{
    const char frame[]="SUBMIT ids 0 3 4 0 1 ids=1\n1 2\nSTOP ids\n";
    FILE *input=bytes_input(frame,sizeof(frame)-1);
    ColiServeCommand command;
    assert(coli_serve_read_command(input,&profile,&command)==COLI_SERVE_READ_BAD_REQUEST);
    assert(command.kind==COLI_SERVE_COMMAND_SUBMIT && !strcmp(command.id,"ids"));
    assert(command.payload==NULL);
    assert(coli_serve_read_command(input,&profile,&command)==COLI_SERVE_READ_OK);
    assert(command.kind==COLI_SERVE_COMMAND_STOP && !strcmp(command.id,"ids"));
    coli_serve_command_dispose(&command);
    fclose(input);
}

static void test_invalid_headers_and_bodies(void)
{
    static const char *invalid_framed[] = {
        "SUBMIT req 0 6 4 0.7 0.95\n123456\nSTOP after\n",
        "SUBMIT req 0 5 0 0.7 0.95\n12345\nSTOP after\n",
        "SUBMIT req 0 5 5 0.7 0.95\n12345\nSTOP after\n",
        "SUBMIT req 0 5 4 nan 0.95\n12345\nSTOP after\n",
        "SUBMIT req 0 5 4 0.7 inf\n12345\nSTOP after\n",
    };
    for (size_t i = 0; i < sizeof(invalid_framed) / sizeof(invalid_framed[0]); i++) {
        FILE *input = bytes_input(invalid_framed[i], strlen(invalid_framed[i]));
        ColiServeCommand command;
        assert(coli_serve_read_command(input, &profile, &command) ==
               COLI_SERVE_READ_BAD_REQUEST);
        assert(coli_serve_read_command(input, &profile, &command) ==
               COLI_SERVE_READ_OK);
        assert(command.kind == COLI_SERVE_COMMAND_STOP);
        assert(strcmp(command.id, "after") == 0);
        coli_serve_command_dispose(&command);
        fclose(input);
    }

    static const char *invalid_unframed[] = {
        "SUBMIT req 0 6 4 0.7 0.95\n",
        "SUBMIT req 0 5 4 0.7 0.95 extra\n",
    };
    for (size_t i = 0; i < sizeof(invalid_unframed) / sizeof(invalid_unframed[0]); i++) {
        FILE *input = bytes_input(invalid_unframed[i], strlen(invalid_unframed[i]));
        ColiServeCommand command;
        assert(coli_serve_read_command(input, &profile, &command) ==
               COLI_SERVE_READ_BAD_FRAME);
        fclose(input);
    }

    /* Regression test for #3336: unknown extension key must skip the payload
     * before returning BAD_REQUEST so payload bytes are never read as commands. */
    static const char injected[] =
        "SUBMIT 1 0 36 16 0.7 1 foo=1\n"
        "hello\n"
        "CANCEL 2\n"
        "SUBMIT 9 0 1 99 0 1\n"
        "X\n"
        "STOP 42\n";
    FILE *inj_in = bytes_input(injected, sizeof(injected) - 1);
    ColiServeCommand inj_cmd;
    assert(coli_serve_read_command(inj_in, &profile, &inj_cmd) ==
           COLI_SERVE_READ_BAD_REQUEST);
    assert(inj_cmd.kind == COLI_SERVE_COMMAND_SUBMIT);
    assert(strcmp(inj_cmd.id, "1") == 0);
    assert(coli_serve_read_command(inj_in, &profile, &inj_cmd) ==
           COLI_SERVE_READ_OK);
    assert(inj_cmd.kind == COLI_SERVE_COMMAND_STOP);
    assert(strcmp(inj_cmd.id, "42") == 0);
    coli_serve_command_dispose(&inj_cmd);
    fclose(inj_in);

    static const char short_body[] = "SUBMIT req 0 5 4 0.7 0.95\nabc";
    FILE *input = bytes_input(short_body, sizeof(short_body) - 1);
    ColiServeCommand command;
    assert(coli_serve_read_command(input, &profile, &command) ==
           COLI_SERVE_READ_BAD_FRAME);
    fclose(input);

    static const char bad_lf[] = "SUBMIT req 0 5 4 0.7 0.95\nabcdeX";
    input = bytes_input(bad_lf, sizeof(bad_lf) - 1);
    assert(coli_serve_read_command(input, &profile, &command) ==
           COLI_SERVE_READ_BAD_FRAME);
    fclose(input);

    char long_id[COLI_SERVE_ID_CAP + 1];
    memset(long_id, 'x', sizeof(long_id) - 1);
    long_id[sizeof(long_id) - 1] = 0;
    char long_header[256];
    int length = snprintf(long_header, sizeof(long_header),
                          "SUBMIT %s 0 0 1 0.7 0.95\n\n", long_id);
    assert(length > 0 && (size_t)length < sizeof(long_header));
    input = bytes_input(long_header, (size_t)length);
    assert(coli_serve_read_command(input, &profile, &command) ==
           COLI_SERVE_READ_BAD_REQUEST);
    fclose(input);

    static const char unknown[] = "PING req\n";
    input = bytes_input(unknown, sizeof(unknown) - 1);
    assert(coli_serve_read_command(input, &profile, &command) ==
           COLI_SERVE_READ_IGNORED);
    fclose(input);

    char long_line[160];
    memset(long_line, 'x', sizeof(long_line));
    long_line[sizeof(long_line) - 2] = '\n';
    long_line[sizeof(long_line) - 1] = 0;
    input = bytes_input(long_line, sizeof(long_line) - 1);
    assert(coli_serve_read_command(input, &profile, &command) ==
           COLI_SERVE_READ_BAD_REQUEST);
    assert(fgetc(input) == EOF);
    fclose(input);

    char overlong_submit[180];
    int s_prefix = snprintf(overlong_submit, sizeof(overlong_submit), "SUBMIT 1 0 5 1 0 1 ");
    assert(s_prefix > 0);
    memset(overlong_submit + s_prefix, 'x', 140);
    overlong_submit[s_prefix + 140] = '\n';
    input = bytes_input(overlong_submit, (size_t)(s_prefix + 141));
    assert(coli_serve_read_command(input, &profile, &command) ==
           COLI_SERVE_READ_BAD_FRAME);
    fclose(input);
}

static void test_writer_golden_bytes(void)
{
    FILE *output = tmpfile();
    assert(output);
    binary_stream(output);
    assert(coli_serve_write_ready(output, 1.25));
    assert(coli_serve_write_accept(output, "req-7", 12));
    static const unsigned char data[] = {'A', '\n', 0, 'B'};
    assert(coli_serve_write_data(output, "req-7", data, sizeof(data)));
    assert(coli_serve_write_tool(output, "req-7", NULL, 0));
    assert(coli_serve_write_tool(output, "req-7", data, sizeof(data)));
    assert(coli_serve_write_error(output, "req-7", "bad\r\nframe"));
    ColiServeDone done = {3, 1.25, 50.0, 1.25, 7, 1};
    assert(coli_serve_write_done(output, "req-7", &done));
    char done_line[128];
    assert(coli_serve_format_done(done_line, sizeof(done_line), "req-7", &done) ==
           (int)strlen("DONE req-7 STAT 3 1.250 50.0 1.25 7 1\n"));
    assert(strcmp(done_line, "DONE req-7 STAT 3 1.250 50.0 1.25 7 1\n") == 0);
    int suffix = 5;
    assert(coli_serve_write_done_i32_suffix(output, "req-v4", &done, &suffix, 1));

    static const unsigned char expected[] =
        "\x01\x01READY\x01\x01\nSTAT 0 0.0 0.0 1.25 0 0\n"
        "ACCEPT req-7 12\n"
        "DATA req-7 4\nA\n\0B\n"
        "TOOL req-7 0\n\n"
        "TOOL req-7 4\nA\n\0B\n"
        "ERROR req-7 bad  frame\n"
        "DONE req-7 STAT 3 1.250 50.0 1.25 7 1\n"
        "DONE req-v4 STAT 3 1.250 50.0 1.25 7 1 5\n";
    unsigned char actual[sizeof(expected) + 16];
    size_t count = read_output(output, actual, sizeof(actual));
    assert(count == sizeof(expected) - 1);
    assert(memcmp(actual, expected, count) == 0);
    fclose(output);
}

/* The handshake with a CAPS line: what the engine loaded, said between READY
 * and STAT so the server knows it before it takes a request. NULL caps must
 * produce the handshake byte for byte as before. */
static void test_ready_caps_golden_bytes(void)
{
    FILE *output = tmpfile();
    assert(output);
    binary_stream(output);
    assert(coli_serve_write_ready_caps(output, 1.25, "vision=1"));
    assert(coli_serve_write_ready_caps(output, 1.25, NULL));
    static const unsigned char expected[] =
        "\x01\x01READY\x01\x01\nCAPS vision=1\nSTAT 0 0.0 0.0 1.25 0 0\n"
        "\x01\x01READY\x01\x01\nSTAT 0 0.0 0.0 1.25 0 0\n";
    unsigned char actual[sizeof(expected) + 16];
    size_t count = read_output(output, actual, sizeof(actual));
    assert(count == sizeof(expected) - 1);
    assert(memcmp(actual, expected, count) == 0);
    fclose(output);
}

/* DECIDE carries a decision engine's record; DECISION frames its answer. The
 * payload is consumed whenever the header parses, so a malformed record never
 * desynchronizes the stream, and a header that does not parse is refused. */
static void test_decide_and_decision(void)
{
    static const char frame[] = "DECIDE d-1 0 5\n{\"a\"}\nSTOP d-1\n";
    FILE *input = bytes_input(frame, sizeof(frame) - 1);
    ColiServeCommand command;
    assert(coli_serve_read_command(input, &profile, &command) == COLI_SERVE_READ_OK);
    assert(command.kind == COLI_SERVE_COMMAND_DECIDE);
    assert(strcmp(command.id, "d-1") == 0);
    assert(command.slot == 0 && command.payload_bytes == 5);
    assert(memcmp(command.payload, "{\"a\"}", 5) == 0 && command.payload[5] == 0);
    coli_serve_command_dispose(&command);
    assert(coli_serve_read_command(input, &profile, &command) == COLI_SERVE_READ_OK);
    assert(command.kind == COLI_SERVE_COMMAND_STOP);
    coli_serve_command_dispose(&command);
    fclose(input);

    static const char *const bad[] = {
        "DECIDE d-2 0 9\n123456789\n", /* over the profile's payload limit */
        "DECIDE d-2 -1 1\nx\n",        /* negative slot */
        "DECIDE d-2 0 1 7\nx\n",       /* a field too many */
    };
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        input = bytes_input(bad[i], strlen(bad[i]));
        assert(coli_serve_read_command(input, &profile, &command) ==
               COLI_SERVE_READ_BAD_REQUEST);
        assert(command.kind == COLI_SERVE_COMMAND_DECIDE);
        coli_serve_command_dispose(&command);
        fclose(input);
    }
    input = bytes_input("DECIDE d-2 0\n", 13);
    assert(coli_serve_read_command(input, &profile, &command) ==
           COLI_SERVE_READ_BAD_FRAME);
    fclose(input);
    static const char short_body[] = "DECIDE d-3 0 4\nab";
    input = bytes_input(short_body, sizeof(short_body) - 1);
    assert(coli_serve_read_command(input, &profile, &command) == COLI_SERVE_READ_BAD_FRAME);
    fclose(input);

    FILE *output = tmpfile();
    assert(output);
    binary_stream(output);
    assert(coli_serve_write_decision(output, "d-1", "{\"answers\":[]}", 14));
    static const unsigned char expected[] = "DECISION d-1 14\n{\"answers\":[]}\n";
    unsigned char actual[sizeof(expected) + 16];
    size_t count = read_output(output, actual, sizeof(actual));
    assert(count == sizeof(expected) - 1);
    assert(memcmp(actual, expected, count) == 0);
    fclose(output);
}

/* TRANSCRIBE carries an upload to a speech-to-text engine, framed as DECIDE: a
 * frame that parses is read whole, and a refused header still consumes its
 * payload, so the base64 audio is never read as the next command. */
static void test_transcribe(void)
{
    static const char frame[] = "TRANSCRIBE t-1 0 5\n{\"a\"}\nSTOP t-1\n";
    FILE *input = bytes_input(frame, sizeof(frame) - 1);
    ColiServeCommand command;
    assert(coli_serve_read_command(input, &profile, &command) == COLI_SERVE_READ_OK);
    assert(command.kind == COLI_SERVE_COMMAND_TRANSCRIBE);
    assert(strcmp(command.id, "t-1") == 0);
    assert(command.slot == 0 && command.payload_bytes == 5);
    assert(memcmp(command.payload, "{\"a\"}", 5) == 0 && command.payload[5] == 0);
    coli_serve_command_dispose(&command);
    assert(coli_serve_read_command(input, &profile, &command) == COLI_SERVE_READ_OK);
    assert(command.kind == COLI_SERVE_COMMAND_STOP);
    coli_serve_command_dispose(&command);
    fclose(input);

    static const char *const bad[] = {
        "TRANSCRIBE t-2 -1 4\nSTOP\nSTOP t-9\n",       /* negative slot */
        "TRANSCRIBE t-2 0 4 7\nSTOP\nSTOP t-9\n",      /* a field too many */
        "TRANSCRIBE t-2 0 9\n123456789\nSTOP t-9\n",   /* over the profile's payload limit */
    };
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        input = bytes_input(bad[i], strlen(bad[i]));
        assert(coli_serve_read_command(input, &profile, &command) ==
               COLI_SERVE_READ_BAD_REQUEST);
        assert(command.kind == COLI_SERVE_COMMAND_TRANSCRIBE);
        coli_serve_command_dispose(&command);
        /* the payload is gone: the next frame is the STOP after it */
        assert(coli_serve_read_command(input, &profile, &command) == COLI_SERVE_READ_OK);
        assert(command.kind == COLI_SERVE_COMMAND_STOP);
        assert(strcmp(command.id, "t-9") == 0);
        coli_serve_command_dispose(&command);
        fclose(input);
    }
}

static void test_allocation_failures_are_fatal_to_the_caller(void)
{
    static const char frame[] = "SUBMIT req 0 1 1 0.7 0.95\nx\n";
    for (int failure = 1; failure <= 2; failure++) {
        FILE *input = bytes_input(frame, sizeof(frame) - 1);
        ColiServeCommand command;
        allocation_count = 0;
        fail_allocation = failure;
        assert(coli_serve_read_command_alloc(input, &profile, &command, fault_alloc) ==
               COLI_SERVE_READ_NOMEM);
        assert(command.payload == NULL);
        if (failure == 1) assert(fgetc(input) == 'S');
        else assert(fgetc(input) == 'x');
        fclose(input);
    }
}

/* The load-time failure class: errno maps to nomem or io, the kinds have
 * their wire words, and the line is one line (a newline in the detail is a
 * space), so the server can read the kind and keep the detail whole. */
static void test_load_fail_kinds_and_line(void)
{
    assert(coli_load_fail_kind_from_errno(ENOMEM) == COLI_LOAD_FAIL_NOMEM);
    assert(coli_load_fail_kind_from_errno(EAGAIN) == COLI_LOAD_FAIL_NOMEM);
    assert(coli_load_fail_kind_from_errno(ENOENT) == COLI_LOAD_FAIL_IO);
    assert(coli_load_fail_kind_from_errno(EACCES) == COLI_LOAD_FAIL_IO);
    assert(coli_load_fail_kind_from_errno(EIO) == COLI_LOAD_FAIL_IO);
    assert(coli_load_fail_kind_from_errno(EMFILE) == COLI_LOAD_FAIL_IO);
    assert(coli_load_fail_kind_from_errno(0) == COLI_LOAD_FAIL_IO);
    assert(strcmp(coli_load_fail_kind_string(COLI_LOAD_FAIL_NOMEM), "nomem") == 0);
    assert(strcmp(coli_load_fail_kind_string(COLI_LOAD_FAIL_IO), "io") == 0);
    assert(strcmp(coli_load_fail_kind_string(COLI_LOAD_FAIL_FORMAT), "format") == 0);
    assert(strcmp(coli_load_fail_kind_string(COLI_LOAD_FAIL_UNSUPPORTED), "unsupported") == 0);

    FILE *output = tmpfile();
    assert(output);
    binary_stream(output);
    assert(coli_serve_write_load_fail(
        output, COLI_LOAD_FAIL_FORMAT,
        "model-00007.safetensors: short read at EOF (off 8, 0/16 bytes)\ntruncated?"));
    static const char expected[] =
        "LOAD_FAIL kind=format model-00007.safetensors: short read at EOF "
        "(off 8, 0/16 bytes) truncated?\n";
    unsigned char bytes[256];
    size_t count = read_output(output, bytes, sizeof(bytes));
    assert(count == sizeof(expected) - 1);
    assert(memcmp(bytes, expected, count) == 0);
    fclose(output);

    output = tmpfile();
    assert(output);
    binary_stream(output);
    assert(coli_serve_write_load_fail(output, COLI_LOAD_FAIL_NOMEM, NULL));
    count = read_output(output, bytes, sizeof(bytes));
    assert(count == 22 && memcmp(bytes, "LOAD_FAIL kind=nomem \n", 22) == 0);
    fclose(output);
}

static void test_done_cached_tokens_golden_bytes(void)
{
    FILE *output = tmpfile();
    assert(output);
    binary_stream(output);

    ColiServeDone zero = {3, 1.25, 50.0, 1.25, 7, 0};
    ColiServeDone partial = {3, 1.25, 50.0, 1.25, 7, 1};
    ColiServeDone clamped = {1, 2.0, 100.0, 1.0, 7, 0};

    assert(coli_serve_write_done_cached(output, "req-0", &zero, 0));
    assert(coli_serve_write_done_cached(output, "req-5", &partial, 5));
    assert(coli_serve_write_done_cached(output, "req-hi", &clamped, 99));
    assert(coli_serve_write_done_cached(output, "req-neg", &clamped, -4));

    char line[128];
    assert(coli_serve_format_done_cached(line, sizeof(line), "req-5", &partial, 5) ==
           (int)strlen("DONE req-5 STAT 3 1.250 50.0 1.25 7 1 cached=5\n"));
    assert(strcmp(line, "DONE req-5 STAT 3 1.250 50.0 1.25 7 1 cached=5\n") == 0);

    static const unsigned char expected[] =
        "DONE req-0 STAT 3 1.250 50.0 1.25 7 0 cached=0\n"
        "DONE req-5 STAT 3 1.250 50.0 1.25 7 1 cached=5\n"
        "DONE req-hi STAT 1 2.000 100.0 1.00 7 0 cached=7\n"
        "DONE req-neg STAT 1 2.000 100.0 1.00 7 0 cached=0\n";
    unsigned char actual[sizeof(expected) + 16];
    size_t count = read_output(output, actual, sizeof(actual));
    assert(count == sizeof(expected) - 1);
    assert(memcmp(actual, expected, count) == 0);
    fclose(output);
}

int main(void)
{
    test_submit_and_controls();
    test_token_ids_rejected_without_losing_frame_boundary();
    test_extension_combinations();
    test_invalid_headers_and_bodies();
    test_writer_golden_bytes();
    test_done_cached_tokens_golden_bytes();
    test_ready_caps_golden_bytes();
    test_decide_and_decision();
    test_transcribe();
    test_allocation_failures_are_fatal_to_the_caller();
    test_load_fail_kinds_and_line();
    puts("serve codec tests: ok");
    return 0;
}
