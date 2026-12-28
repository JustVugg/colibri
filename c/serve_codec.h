#ifndef COLI_SERVE_CODEC_H
#define COLI_SERVE_CODEC_H

#include <errno.h>
#include <math.h>
#include "decode_batch.h"   /* ColiSubmit, coli_submit_ext, coli_logprob_tail */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "compat.h"
#include "load_fail.h"   /* LOAD_FAIL kind=<kind> <detail>: the handshake that never reaches READY */

/* Transport only: parse and emit frames. Admission, queueing, cancellation,
 * KV ownership, scheduling, and generation remain with each family engine. */

#define COLI_SERVE_ID_CAP 64

typedef enum {
    COLI_SERVE_COMMAND_UNKNOWN = 0,
    COLI_SERVE_COMMAND_SUBMIT,
    COLI_SERVE_COMMAND_STOP,
    COLI_SERVE_COMMAND_CANCEL,
    /* IMAGE <id> <bytes> <grid_h> <grid_w>\n<payload>\n, annunciato subito prima
     * del SUBMIT a cui appartiene. Un motore di solo testo che non lo gestisce lo
     * vede come un comando che non sa trattare e lo rifiuta, che e' la risposta
     * giusta: meglio dire di no che accettare una foto e ignorarla. */
    COLI_SERVE_COMMAND_IMAGE,
    /* DECIDE <id> <slot> <bytes>\n<payload>\n: one closed decision for a decision
     * engine (docs/serve_protocol.md). The payload is a JSON record -- the state and
     * the typed questions with their options in order -- and the answer comes back
     * as one DECISION frame followed by DONE. An engine that does not decide never
     * receives it: the gateway sends it only after the engine announced decide=1 in
     * its CAPS line. */
    COLI_SERVE_COMMAND_DECIDE,
    /* TRANSCRIBE <id> <slot> <bytes>\n<payload>\n: audio transcription request.
     * Payload is JSON: {"filename":"...","audio_b64":"...","language":..., ...}.
     * The engine answers with a TRANSCRIPT frame followed by DONE. */
    COLI_SERVE_COMMAND_TRANSCRIBE,
} ColiServeCommandKind;

typedef enum {
    COLI_SERVE_READ_EOF = -1,
    COLI_SERVE_READ_BAD_FRAME = -2,
    COLI_SERVE_READ_NOMEM = -3,
    COLI_SERVE_READ_BAD_REQUEST = -4,
    COLI_SERVE_READ_IGNORED = 0,
    COLI_SERVE_READ_OK = 1,
} ColiServeReadResult;

typedef struct {
    size_t max_header_bytes;
    uint64_t max_payload_bytes;
    uint64_t max_extension_bytes;
    int max_tokens;
    int require_exact_lf;
    int require_finite_sampling;
    int allow_extension_bytes;
    int allow_prefix_hint;
} ColiServeWireProfile;

typedef struct {
    ColiServeCommandKind kind;
    char id[COLI_SERVE_ID_CAP];
    int slot;
    uint64_t payload_bytes;
    int max_tokens;
    float temperature;
    float top_p;
    uint64_t extension_bytes;
    int prefix_bytes;
    /* IMAGE: la griglia di patch che accompagna il payload. Zero per ogni altro
     * comando. */
    int grid_h, grid_w;
    /* SUBMIT logprobs=k: emissione top-k per token. 0 = canale spento.
     * Le chiavi key=value stanno dopo i campi posizionali e usano lo
     * stesso namespace di decode_batch.h, non un secondo dialetto. */
    int logprobs;
    int pin;        /* SUBMIT pin=1, vedi decode_batch.h */
    int has_seed;   /* SUBMIT seed=<n>, vedi decode_batch.h */
    unsigned long long seed;
    unsigned char *payload;
} ColiServeCommand;

typedef struct {
    int completion_tokens;
    double tokens_per_second;
    double cache_hit_percent;
    double rss_gb;
    int prompt_tokens;
    int length_limited;
} ColiServeDone;

static inline void coli_serve_command_dispose(ColiServeCommand *command)
{
    if (!command) return;
    free(command->payload);
    memset(command, 0, sizeof(*command));
}

static inline void coli_serve_stdio_init(void)
{
    coli_serve_binary_mode();
    setvbuf(stdin, NULL, _IONBF, 0);
}

static inline unsigned char *coli_serve_command_take_payload(ColiServeCommand *command)
{
    unsigned char *payload = command ? command->payload : NULL;
    if (command) command->payload = NULL;
    return payload;
}

static inline unsigned char *coli_serve_command_extension(ColiServeCommand *command)
{
    if (!command || !command->payload || !command->extension_bytes) return NULL;
    return command->payload + (size_t)command->payload_bytes + 1;
}

static inline int coli_serve_parse_i32(const char *text, int *value)
{
    char *end = NULL;
    errno = 0;
    long parsed = strtol(text, &end, 10);
    if (errno || !end || *end || parsed < INT32_MIN || parsed > INT32_MAX) return 0;
    *value = (int)parsed;
    return 1;
}

static inline int coli_serve_parse_u64(const char *text, uint64_t *value)
{
    char *end = NULL;
    if (!text[0] || text[0] == '-') return 0;
    errno = 0;
    unsigned long long parsed = strtoull(text, &end, 10);
    if (errno || !end || *end) return 0;
    *value = (uint64_t)parsed;
    return 1;
}

static inline int coli_serve_parse_f32(const char *text, float *value)
{
    char *end = NULL;
    float parsed = strtof(text, &end);
    if (!end || end == text || *end) return 0;
    *value = parsed;
    return 1;
}

static inline void coli_serve_classify_line(
    const char *line, ColiServeCommand *command)
{
    const char *cursor = line;
    while (*cursor == ' ' || *cursor == '\t') cursor++;
    const char *name = cursor;
    while (*cursor && *cursor != ' ' && *cursor != '\t') cursor++;
    size_t name_size = (size_t)(cursor - name);
    if (name_size == 6 && !memcmp(name, "SUBMIT", 6))
        command->kind = COLI_SERVE_COMMAND_SUBMIT;
    else if (name_size == 4 && !memcmp(name, "STOP", 4))
        command->kind = COLI_SERVE_COMMAND_STOP;
    else if (name_size == 6 && !memcmp(name, "CANCEL", 6))
        command->kind = COLI_SERVE_COMMAND_CANCEL;
    else if (name_size == 5 && !memcmp(name, "IMAGE", 5))
        command->kind = COLI_SERVE_COMMAND_IMAGE;
    else if (name_size == 6 && !memcmp(name, "DECIDE", 6))
        command->kind = COLI_SERVE_COMMAND_DECIDE;
    else if (name_size == 10 && !memcmp(name, "TRANSCRIBE", 10))
        command->kind = COLI_SERVE_COMMAND_TRANSCRIBE;
    else
        return;
    while (*cursor == ' ' || *cursor == '\t') cursor++;
    const char *id = cursor;
    while (*cursor && *cursor != ' ' && *cursor != '\t') cursor++;
    size_t id_size = (size_t)(cursor - id);
    if (id_size && id_size < sizeof(command->id)) {
        memcpy(command->id, id, id_size);
        command->id[id_size] = 0;
    }
}

/* Read an already-sized SUBMIT body into caller-owned buffers. Header dialect,
 * allocation and NUL termination remain with the caller. EOF means a short
 * payload/extension read; BAD_FRAME means a missing or invalid delimiter. */
static inline ColiServeReadResult coli_serve_read_submit_body(
    FILE *input, void *payload, size_t payload_bytes,
    void *extension, size_t extension_bytes, int require_exact_lf)
{
    if ((payload_bytes && fread(payload, 1, payload_bytes, input) != payload_bytes) ||
        (extension_bytes && fread(extension, 1, extension_bytes, input) != extension_bytes))
        return COLI_SERVE_READ_EOF;
    int terminator = fgetc(input);
    if (terminator == EOF || (require_exact_lf && terminator != '\n'))
        return COLI_SERVE_READ_BAD_FRAME;
    return COLI_SERVE_READ_OK;
}

static inline ColiServeReadResult coli_serve_skip_body(
    FILE *input, uint64_t total_bytes, int require_exact_lf)
{
    unsigned char sink[4096];
    uint64_t left = total_bytes;
    while (left) {
        size_t chunk = left > sizeof(sink) ? sizeof(sink) : (size_t)left;
        if (fread(sink, 1, chunk, input) != chunk)
            return COLI_SERVE_READ_BAD_FRAME;
        left -= chunk;
    }
    int terminator = fgetc(input);
    if (terminator == EOF)
        return COLI_SERVE_READ_BAD_FRAME;
    if (require_exact_lf) {
        if (terminator != '\n') return COLI_SERVE_READ_BAD_FRAME;
    } else if (terminator != '\n' && !(terminator == '\r' && fgetc(input) == '\n')) {
        return COLI_SERVE_READ_BAD_FRAME;
    }
    return COLI_SERVE_READ_OK;
}

static inline ColiServeReadResult coli_serve_reject_framed(
    FILE *input, int has_len, uint64_t total_bytes, int require_exact_lf)
{
    if (!has_len) return COLI_SERVE_READ_BAD_FRAME;
    return coli_serve_skip_body(input, total_bytes, require_exact_lf) == COLI_SERVE_READ_OK
               ? COLI_SERVE_READ_BAD_REQUEST
               : COLI_SERVE_READ_BAD_FRAME;
}

static inline ColiServeReadResult coli_serve_read_command_alloc(
    FILE *input, const ColiServeWireProfile *profile, ColiServeCommand *command,
    void *(*allocate)(size_t))
{
    char *line;
    size_t count = 0;
    char *fields[12];   /* command + eight positional fields + three extension keys */
    int nfields = 0;

    if (!input || !profile || !command) return COLI_SERVE_READ_BAD_FRAME;
    memset(command, 0, sizeof(*command));
    size_t maximum = profile->max_header_bytes ? profile->max_header_bytes : 4096;
    if (maximum == SIZE_MAX) return COLI_SERVE_READ_NOMEM;
    line = allocate(maximum + 1);
    if (!line) return COLI_SERVE_READ_NOMEM;
    for (;;) {
        int ch = fgetc(input);
        if (ch == EOF) {
            free(line);
            return count ? COLI_SERVE_READ_BAD_FRAME : COLI_SERVE_READ_EOF;
        }
        if (ch == '\n') break;
        if (count == maximum) {
            do ch = fgetc(input); while (ch != EOF && ch != '\n');
            line[count] = 0;
            coli_serve_classify_line(line, command);
            free(line);
            return (command->kind == COLI_SERVE_COMMAND_SUBMIT ||
                    command->kind == COLI_SERVE_COMMAND_IMAGE ||
                    command->kind == COLI_SERVE_COMMAND_DECIDE)
                       ? COLI_SERVE_READ_BAD_FRAME
                       : COLI_SERVE_READ_BAD_REQUEST;
        }
        line[count++] = (char)ch;
    }
    line[count] = 0;
    if (count && line[count - 1] == '\r') line[--count] = 0;
    coli_serve_classify_line(line, command);

    char *cursor = line;
    while (*cursor) {
        while (*cursor == ' ' || *cursor == '\t') cursor++;
        if (!*cursor) break;
        if (nfields == (int)(sizeof(fields) / sizeof(fields[0]))) {
            int framed = !strcmp(fields[0], "SUBMIT") ||
                         !strcmp(fields[0], "IMAGE") ||
                         !strcmp(fields[0], "DECIDE");
            free(line);
            return framed ? COLI_SERVE_READ_BAD_FRAME : COLI_SERVE_READ_BAD_REQUEST;
        }
        fields[nfields++] = cursor;
        while (*cursor && *cursor != ' ' && *cursor != '\t') cursor++;
        if (*cursor) *cursor++ = 0;
    }
    if (!nfields) {
        free(line);
        return COLI_SERVE_READ_IGNORED;
    }
    if (!strcmp(fields[0], "SUBMIT")) command->kind = COLI_SERVE_COMMAND_SUBMIT;
    else if (!strcmp(fields[0], "STOP")) command->kind = COLI_SERVE_COMMAND_STOP;
    else if (!strcmp(fields[0], "CANCEL")) command->kind = COLI_SERVE_COMMAND_CANCEL;
    else if (!strcmp(fields[0], "IMAGE")) command->kind = COLI_SERVE_COMMAND_IMAGE;
    else if (!strcmp(fields[0], "DECIDE")) command->kind = COLI_SERVE_COMMAND_DECIDE;
    else if (!strcmp(fields[0], "TRANSCRIBE")) command->kind = COLI_SERVE_COMMAND_TRANSCRIBE;
    else {
        free(line);
        return COLI_SERVE_READ_IGNORED;
    }
    if (nfields < 2 || strlen(fields[1]) >= sizeof(command->id)) {
        if (command->kind == COLI_SERVE_COMMAND_IMAGE) {
            uint64_t pbytes = 0;
            int has_len = (nfields >= 3 && coli_serve_parse_u64(fields[2], &pbytes));
            free(line);
            return coli_serve_reject_framed(input, has_len, pbytes, 0);
        }
        if (command->kind == COLI_SERVE_COMMAND_DECIDE ||
            command->kind == COLI_SERVE_COMMAND_TRANSCRIBE) {
            uint64_t pbytes = 0;
            int has_len = (nfields >= 4 && coli_serve_parse_u64(fields[3], &pbytes));
            free(line);
            return coli_serve_reject_framed(input, has_len, pbytes, 0);
        }
        if (command->kind == COLI_SERVE_COMMAND_SUBMIT) {
            int pos = nfields;
            for (int f = 7; f < nfields; f++)
                if (strchr(fields[f], '=')) { pos = f; break; }
            uint64_t pbytes = 0, ebytes = 0;
            int has_len = (pos >= 4 && coli_serve_parse_u64(fields[3], &pbytes));
            if (has_len && pos >= 8) {
                if (!profile->allow_extension_bytes || !coli_serve_parse_u64(fields[7], &ebytes))
                    has_len = 0;
            }
            if (has_len && pbytes > UINT64_MAX - ebytes) has_len = 0;
            free(line);
            return coli_serve_reject_framed(input, has_len, pbytes + ebytes,
                                            profile->require_exact_lf);
        }
        free(line);
        return COLI_SERVE_READ_BAD_REQUEST;
    }
    memcpy(command->id, fields[1], strlen(fields[1]) + 1);
    if (command->kind == COLI_SERVE_COMMAND_STOP ||
        command->kind == COLI_SERVE_COMMAND_CANCEL) {
        if (nfields != 2) { free(line); return COLI_SERVE_READ_BAD_REQUEST; }
        free(line);
        return COLI_SERVE_READ_OK;
    }
    if (command->kind == COLI_SERVE_COMMAND_IMAGE) {
        /* IMAGE <id> <bytes> <grid_h> <grid_w>\n<payload>\n
         *
         * Il payload va consumato SEMPRE, anche quando il motore non sa cosa
         * farsene: lasciarlo nello stream sposterebbe il frame successivo di
         * qualche megabyte e il gateway leggerebbe pixel come se fossero
         * un'intestazione. Per questo il rifiuto vive nel chiamante, non qui. */
        uint64_t skip_bytes = 0;
        int has_len = (nfields >= 3 && coli_serve_parse_u64(fields[2], &skip_bytes));
        if (nfields != 5 ||
            !coli_serve_parse_u64(fields[2], &command->payload_bytes) ||
            !coli_serve_parse_i32(fields[3], &command->grid_h) ||
            !coli_serve_parse_i32(fields[4], &command->grid_w) ||
            command->payload_bytes > profile->max_payload_bytes ||
            command->grid_h < 1 || command->grid_w < 1) {
            free(line);
            return coli_serve_reject_framed(input, has_len, skip_bytes, 0);
        }
        free(line);
        command->payload = (unsigned char *)allocate((size_t)command->payload_bytes + 1);
        if (!command->payload) return COLI_SERVE_READ_NOMEM;
        if (command->payload_bytes &&
            fread(command->payload, 1, (size_t)command->payload_bytes, input)
                != (size_t)command->payload_bytes) {
            coli_serve_command_dispose(command);
            return COLI_SERVE_READ_BAD_FRAME;
        }
        command->payload[command->payload_bytes] = 0;
        int terminator = fgetc(input);
        if (terminator != '\n' && !(terminator == '\r' && fgetc(input) == '\n')) {
            coli_serve_command_dispose(command);
            return COLI_SERVE_READ_BAD_FRAME;
        }
        return COLI_SERVE_READ_OK;
    }
    if (command->kind == COLI_SERVE_COMMAND_DECIDE ||
        command->kind == COLI_SERVE_COMMAND_TRANSCRIBE) {
        /* DECIDE or TRANSCRIBE <id> <slot> <bytes>\n<payload>\n. Same rule as IMAGE: the
         * payload is consumed whenever the header parses, so an engine that cannot decide
         * (or transcribe) answers with an ERROR and the next frame still starts on a header. */
        uint64_t skip_bytes = 0;
        int has_len = (nfields >= 4 && coli_serve_parse_u64(fields[3], &skip_bytes));
        if (nfields != 4 ||
            !coli_serve_parse_i32(fields[2], &command->slot) ||
            !coli_serve_parse_u64(fields[3], &command->payload_bytes) ||
            command->payload_bytes > profile->max_payload_bytes ||
            command->slot < 0) {
            free(line);
            return coli_serve_reject_framed(input, has_len, skip_bytes, 0);
        }
        free(line);
        command->payload = (unsigned char *)allocate((size_t)command->payload_bytes + 1);
        if (!command->payload) return COLI_SERVE_READ_NOMEM;
        if (command->payload_bytes &&
            fread(command->payload, 1, (size_t)command->payload_bytes, input)
                != (size_t)command->payload_bytes) {
            coli_serve_command_dispose(command);
            return COLI_SERVE_READ_BAD_FRAME;
        }
        command->payload[command->payload_bytes] = 0;
        int terminator = fgetc(input);
        if (terminator != '\n' && !(terminator == '\r' && fgetc(input) == '\n')) {
            coli_serve_command_dispose(command);
            return COLI_SERVE_READ_BAD_FRAME;
        }
        return COLI_SERVE_READ_OK;
    }
    int minimum_fields = 7;
    int maximum_fields = minimum_fields + !!profile->allow_extension_bytes +
                         !!profile->allow_prefix_hint;
    /* I token key=value vengono dopo i campi posizionali. Il primo campo che
     * contiene '=' apre l'estensione: da li in poi il conteggio posizionale si
     * ferma, e le regole (chiavi note, niente duplicati, valori in campo) sono
     * quelle di coli_submit_ext, non una seconda copia scritta qui. */
    int positional = nfields;
    for (int f = minimum_fields; f < nfields; f++)
        if (strchr(fields[f], '=')) { positional = f; break; }
    uint64_t skip_pbytes = 0, skip_ebytes = 0;
    int has_len = (positional >= 4 && coli_serve_parse_u64(fields[3], &skip_pbytes));
    if (has_len && positional >= 8) {
        if (!profile->allow_extension_bytes || !coli_serve_parse_u64(fields[7], &skip_ebytes))
            has_len = 0;
    }
    if (has_len && skip_pbytes > UINT64_MAX - skip_ebytes)
        has_len = 0;
    command->logprobs = 0;
    command->pin = 0;
    command->has_seed = 0;
    command->seed = 0;
    int token_ids = 0;
    if (positional < nfields) {
        char ext[128]; size_t used = 0; ext[0] = 0;
        for (int f = positional; f < nfields; f++) {
            size_t need = strlen(fields[f]) + 1;
            if (used + need + 1 >= sizeof ext) {
                free(line);
                return coli_serve_reject_framed(input, has_len, skip_pbytes + skip_ebytes,
                                                profile->require_exact_lf);
            }
            ext[used++] = ' ';
            memcpy(ext + used, fields[f], need);
            used += need - 1;
        }
        {
            ColiSubmit tmp;
            memset(&tmp, 0, sizeof tmp);
            if (!coli_submit_ext(ext, &tmp)) {
                free(line);
                return coli_serve_reject_framed(input, has_len, skip_pbytes + skip_ebytes,
                                                profile->require_exact_lf);
            }
            command->logprobs = tmp.logprobs;
            command->pin = tmp.pin;
            command->has_seed = tmp.has_seed;
            command->seed = tmp.seed;
            token_ids = tmp.tok_ids;
        }
    }
    if (positional < minimum_fields || positional > maximum_fields ||
        (positional >= 8 && !profile->allow_extension_bytes) ||
        (positional >= 9 && (!profile->allow_prefix_hint ||
                          !profile->allow_extension_bytes))) {
        free(line);
        return coli_serve_reject_framed(input, has_len, skip_pbytes + skip_ebytes,
                                        profile->require_exact_lf);
    }
    command->extension_bytes = 0;
    command->prefix_bytes = 0;
    if (!coli_serve_parse_i32(fields[2], &command->slot) ||
        !coli_serve_parse_u64(fields[3], &command->payload_bytes) ||
        !coli_serve_parse_i32(fields[4], &command->max_tokens) ||
        !coli_serve_parse_f32(fields[5], &command->temperature) ||
        !coli_serve_parse_f32(fields[6], &command->top_p) ||
        (positional >= 8 &&
         !coli_serve_parse_u64(fields[7], &command->extension_bytes)) ||
        (positional >= 9 && !coli_serve_parse_i32(fields[8], &command->prefix_bytes)) ||
        command->payload_bytes > profile->max_payload_bytes ||
        command->extension_bytes > profile->max_extension_bytes ||
        /* max_tokens=0 vale SOLO in modalita jev (logprobs>0) e vuol dire
         * "leggi il prompt e fermati", niente generazione. Senza, chi punteggia
         * un menu chiuso deve chiedere almeno un token, e quel token lo paga:
         * un passo di decodifica completo per opzione, buttato via. Misurato su
         * qwen36: raddoppia il costo di un'opzione da un token. Una richiesta
         * che non chiede logprobs continua a essere rifiutata a 0, come prima. */
        (command->max_tokens < 1 &&
         !(command->max_tokens == 0 && command->logprobs > 0)) ||
        (profile->max_tokens && command->max_tokens > profile->max_tokens) ||
        (profile->require_finite_sampling &&
         (!isfinite(command->temperature) || !isfinite(command->top_p)))) {
        free(line);
        return coli_serve_reject_framed(input, has_len, skip_pbytes + skip_ebytes,
                                        profile->require_exact_lf);
    }
    free(line);

    if (command->payload_bytes > SIZE_MAX - 1 ||
        command->extension_bytes > SIZE_MAX - 1 - (size_t)command->payload_bytes)
        return COLI_SERVE_READ_NOMEM;
    size_t payload_bytes = (size_t)command->payload_bytes;
    size_t extension_bytes = (size_t)command->extension_bytes;
    command->payload = allocate(payload_bytes + 1 + extension_bytes);
    if (!command->payload) return COLI_SERVE_READ_NOMEM;
    if (coli_serve_read_submit_body(input, command->payload, payload_bytes,
            command->payload + payload_bytes + 1, extension_bytes,
            profile->require_exact_lf) != COLI_SERVE_READ_OK) {
        coli_serve_command_dispose(command);
        return COLI_SERVE_READ_BAD_FRAME;
    }
    command->payload[payload_bytes] = 0;
    /* Shared-reader consumers tokenize text; none implements ids=1. Consume a
     * well-framed body before refusing it so callers that continue do not read
     * its bytes as commands. Keep the request ID for their error response.
     * GLM's numeric-header reader implements token IDs separately. */
    if (token_ids) {
        free(command->payload);
        command->payload = NULL;
        return COLI_SERVE_READ_BAD_REQUEST;
    }
    return COLI_SERVE_READ_OK;
}

static inline ColiServeReadResult coli_serve_read_command(
    FILE *input, const ColiServeWireProfile *profile, ColiServeCommand *command)
{
    return coli_serve_read_command_alloc(input, profile, command, malloc);
}

/* The handshake, with an optional CAPS line between READY and STAT: what the
 * engine loaded, as "key=value ..." (today `vision=0|1`). It sits BEFORE the
 * status line on purpose: the server reads it while it waits for STAT, so it
 * knows what it serves before the first request arrives. NULL writes the
 * handshake exactly as coli_serve_write_ready() always has. */
static inline int coli_serve_write_ready_caps(FILE *output, double rss_gb, const char *caps)
{
    if (fputs("\x01\x01READY\x01\x01\n", output) == EOF ||
        (caps && fprintf(output, "CAPS %s\n", caps) < 0) ||
        fprintf(output, "STAT 0 0.0 0.0 %.2f 0 0\n", rss_gb) < 0)
        return 0;
    return fflush(output) == 0;
}

static inline int coli_serve_write_ready(FILE *output, double rss_gb)
{
    return coli_serve_write_ready_caps(output, rss_gb, NULL);
}

static inline int coli_serve_write_accept(FILE *output, const char *id, int prompt_tokens)
{
    return fprintf(output, "ACCEPT %s %d\n", id, prompt_tokens) >= 0 &&
           fflush(output) == 0;
}

static inline int coli_serve_write_data(
    FILE *output, const char *id, const void *data, size_t bytes)
{
    if (fprintf(output, "DATA %s %zu\n", id, bytes) < 0 ||
        (bytes && fwrite(data, 1, bytes, output) != bytes) ||
        fputc('\n', output) == EOF)
        return 0;
    return fflush(output) == 0;
}

/* Come coli_serve_write_data, ma con la coda numerica del canale logprobs
 * appesa all'intestazione: "DATA <id> <n> <lp> <k> [tid tlp]*k". Un frame per
 * token, perche un client che punteggia vuole i token, non il testo accorpato.
 * Si usa SOLO quando la richiesta ha chiesto logprobs=k: senza, il frame resta
 * quello legacy byte per byte, e un gateway vecchio non vede mai questa forma. */
static inline int coli_serve_write_data_lp(
    FILE *output, const char *id, const void *data, size_t bytes, const char *tail)
{
    if (fprintf(output, "DATA %s %zu%s\n", id, bytes, tail ? tail : "") < 0 ||
        (bytes && fwrite(data, 1, bytes, output) != bytes) ||
        fputc('\n', output) == EOF)
        return 0;
    return fflush(output) == 0;
}

/* Prompt read-out keeps the token position before the family-computed numeric
 * tail. Token decoding and logprob arithmetic remain with the engine. */
static inline int coli_serve_write_echo_lp(
    FILE *output, const char *id, const void *data, size_t bytes,
    int position, const char *tail)
{
    if (fprintf(output, "ECHO %s %zu %d%s\n", id, bytes, position, tail ? tail : "") < 0 ||
        (bytes && fwrite(data, 1, bytes, output) != bytes) ||
        fputc('\n', output) == EOF)
        return 0;
    return fflush(output) == 0;
}

/* Engine-authenticated structured tool output. The payload is opaque to this
 * transport; the gateway applies the active family parser. A zero-byte frame
 * declares the sideband authoritative for the request, so ordinary DATA that
 * merely resembles a tool marker is never promoted into a tool call. */
static inline int coli_serve_write_tool(
    FILE *output, const char *id, const void *data, size_t bytes)
{
    if (fprintf(output, "TOOL %s %zu\n", id, bytes) < 0 ||
        (bytes && fwrite(data, 1, bytes, output) != bytes) ||
        fputc('\n', output) == EOF)
        return 0;
    return fflush(output) == 0;
}

/* A decision engine's answer to DECIDE: "DECISION <id> <n>\n<n bytes of JSON>\n",
 * written once per request and followed by DONE. The JSON is the engine's; the
 * transport only frames it. */
static inline int coli_serve_write_decision(
    FILE *output, const char *id, const void *data, size_t bytes)
{
    if (fprintf(output, "DECISION %s %zu\n", id, bytes) < 0 ||
        (bytes && fwrite(data, 1, bytes, output) != bytes) ||
        fputc('\n', output) == EOF)
        return 0;
    return fflush(output) == 0;
}

static inline int coli_serve_write_error(FILE *output, const char *id, const char *message)
{
    if (fprintf(output, "ERROR %s ", id && *id ? id : "0") < 0) return 0;
    for (const unsigned char *p = (const unsigned char *)(message ? message : ""); *p; p++) {
        unsigned char ch = (*p == '\r' || *p == '\n') ? ' ' : *p;
        if (fputc(ch, output) == EOF) return 0;
    }
    return fputc('\n', output) != EOF && fflush(output) == 0;
}

static inline int coli_serve_clamp_cached_tokens(int cached_tokens, int prompt_tokens)
{
    int cached = cached_tokens < 0 ? 0 : cached_tokens;
    if (prompt_tokens >= 0 && cached > prompt_tokens)
        cached = prompt_tokens;
    return cached;
}

static inline int coli_serve_write_done(
    FILE *output, const char *id, const ColiServeDone *done)
{
    if (fprintf(output, "DONE %s STAT %d %.3f %.1f %.2f %d %d\n", id,
                done->completion_tokens, done->tokens_per_second,
                done->cache_hit_percent, done->rss_gb, done->prompt_tokens,
                done->length_limited) < 0)
        return 0;
    return fflush(output) == 0;
}

static inline int coli_serve_write_done_cached(
    FILE *output, const char *id, const ColiServeDone *done, int cached_tokens)
{
    if (fprintf(output, "DONE %s STAT %d %.3f %.1f %.2f %d %d cached=%d\n", id,
                done->completion_tokens, done->tokens_per_second,
                done->cache_hit_percent, done->rss_gb, done->prompt_tokens,
                done->length_limited,
                coli_serve_clamp_cached_tokens(cached_tokens, done->prompt_tokens)) < 0)
        return 0;
    return fflush(output) == 0;
}

static inline int coli_serve_write_done_i32_suffix(
    FILE *output, const char *id, const ColiServeDone *done,
    const int *suffix, size_t suffix_count)
{
    if (fprintf(output, "DONE %s STAT %d %.3f %.1f %.2f %d %d", id,
                done->completion_tokens, done->tokens_per_second,
                done->cache_hit_percent, done->rss_gb, done->prompt_tokens,
                done->length_limited) < 0)
        return 0;
    for (size_t i = 0; i < suffix_count; i++)
        if (fprintf(output, " %d", suffix[i]) < 0) return 0;
    return fputc('\n', output) != EOF && fflush(output) == 0;
}

static inline int coli_serve_format_done(
    char *output, size_t capacity, const char *id, const ColiServeDone *done)
{
    int count = snprintf(output, capacity,
                         "DONE %s STAT %d %.3f %.1f %.2f %d %d\n", id,
                         done->completion_tokens, done->tokens_per_second,
                         done->cache_hit_percent, done->rss_gb,
                         done->prompt_tokens, done->length_limited);
    return count >= 0 && (size_t)count < capacity ? count : -1;
}

static inline int coli_serve_format_done_cached(
    char *output, size_t capacity, const char *id, const ColiServeDone *done,
    int cached_tokens)
{
    int count = snprintf(output, capacity,
                         "DONE %s STAT %d %.3f %.1f %.2f %d %d cached=%d\n", id,
                         done->completion_tokens, done->tokens_per_second,
                         done->cache_hit_percent, done->rss_gb,
                         done->prompt_tokens, done->length_limited,
                         coli_serve_clamp_cached_tokens(cached_tokens, done->prompt_tokens));
    return count >= 0 && (size_t)count < capacity ? count : -1;
}

#endif
