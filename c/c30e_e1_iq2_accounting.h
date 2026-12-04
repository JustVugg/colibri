#ifndef C30E_E1_IQ2_ACCOUNTING_H
#define C30E_E1_IQ2_ACCOUNTING_H

/*
 * Standalone E1 groundwork, not runtime instrumentation. Every count is in
 * output-row dot products: S activation rows × O weight-output rows × M
 * matrices. They are not tokens, dispatches or matrix/activation-row pairs.
 * One record describes one logical operation; callers own synchronization.
 * A rejected transition poisons the record until reinitialization. Callers
 * must not reinitialize an in-flight operation and must publish invalid
 * outcomes as failures. These functions do not observe execution themselves.
 */
#include <stdint.h>
#include <stddef.h>
#include <string.h>

typedef enum {
    E1_PHASE_PREFILL = 1, E1_PHASE_DECODE, E1_PHASE_VERIFY
} e1_phase;

typedef enum {
    E1_REASON_NONE = 0,
    E1_REASON_DISABLED, E1_REASON_FORMAT, E1_REASON_SHAPE,
    E1_REASON_UNREGISTERED, E1_REASON_BACKEND, E1_REASON_DISPATCH,
    E1_REASON_COMPLETION, E1_REASON_FAILURE_UNKNOWN
} e1_reason;

typedef enum {
    E1_NEW = 0, E1_ELIGIBLE, E1_GPU_ACTIVE, E1_CPU_REQUIRED,
    E1_DONE_GPU, E1_DONE_CPU, E1_INVALID
} e1_state;

typedef struct {
    e1_phase phase;
    e1_state state;
    e1_reason reason;
    uint64_t rows;
    /* Completed GPU work can be discarded when the whole operation falls back. */
    uint64_t gpu_completed_rows;
    uint64_t final_gpu_rows;
    uint64_t final_cpu_rows;
} e1_iq2_account;

/* Geometry conversion for same-shaped matrices; never wrap a denominator. */
static inline int e1_iq2_work_units(uint64_t matrices, uint64_t activations,
                                     uint64_t outputs, uint64_t *units) {
    if (!units) return 0;
    *units = 0;
    if (!matrices || !activations || !outputs ||
        matrices > UINT64_MAX / activations) return 0;
    uint64_t n = matrices * activations;
    if (n > UINT64_MAX / outputs) return 0;
    *units = n * outputs;
    return 1;
}

static inline int e1_iq2_invalid(e1_iq2_account *a) {
    if (a) a->state = E1_INVALID;
    return 0;
}

static inline int e1_iq2_init(e1_iq2_account *a, e1_phase phase,
                               uint64_t rows) {
    if (!a) return 0;
    memset(a, 0, sizeof(*a));
    a->state = E1_INVALID;
    if (phase < E1_PHASE_PREFILL || phase > E1_PHASE_VERIFY || !rows)
        return 0;
    a->phase = phase;
    a->rows = rows;
    a->state = E1_NEW;
    return 1;
}

/* Eligibility is an explicit decision, not inferred from a dispatch attempt. */
static inline int e1_iq2_eligibility(e1_iq2_account *a, int eligible,
                                      e1_reason reason) {
    if (!a) return 0;
    if (a->state != E1_NEW ||
        (eligible != 0 && eligible != 1) ||
        (eligible && reason != E1_REASON_NONE) ||
        (!eligible && (reason < E1_REASON_DISABLED ||
                       reason > E1_REASON_UNREGISTERED)))
        return e1_iq2_invalid(a);
    a->reason = reason;
    a->state = eligible ? E1_ELIGIBLE : E1_CPU_REQUIRED;
    return 1;
}

static inline int e1_iq2_gpu_begin(e1_iq2_account *a) {
    if (!a) return 0;
    if (a->state != E1_ELIGIBLE) return e1_iq2_invalid(a);
    a->state = E1_GPU_ACTIVE;
    return 1;
}

/* Only successfully completed work is recorded, never submitted work. */
static inline int e1_iq2_gpu_completed(e1_iq2_account *a, uint64_t rows) {
    if (!a) return 0;
    if (a->state != E1_GPU_ACTIVE || !rows ||
        a->gpu_completed_rows > a->rows ||
        rows > a->rows - a->gpu_completed_rows)
        return e1_iq2_invalid(a);
    a->gpu_completed_rows += rows;
    return 1;
}

/* Backend setup or an opaque failure can occur before begin; dispatch and
 * completion labels require direct evidence and follow begin. */
static inline int e1_iq2_gpu_failure(e1_iq2_account *a, e1_reason reason) {
    if (!a) return 0;
    if (!((a->state == E1_ELIGIBLE &&
           (reason == E1_REASON_BACKEND || reason == E1_REASON_FAILURE_UNKNOWN)) ||
           (a->state == E1_GPU_ACTIVE &&
            (reason == E1_REASON_DISPATCH || reason == E1_REASON_COMPLETION ||
             reason == E1_REASON_FAILURE_UNKNOWN))))
        return e1_iq2_invalid(a);
    a->reason = reason;
    a->state = E1_CPU_REQUIRED;
    return 1;
}

/* Aggregates are caller-synchronized; failure clears output to prevent stale use. */
static inline int e1_iq2_add_units(uint64_t a, uint64_t b, uint64_t *out) {
    if (!out) return 0;
    *out = 0;
    if (a > UINT64_MAX - b) return 0;
    *out = a + b;
    return 1;
}

static inline int e1_iq2_finish_gpu(e1_iq2_account *a) {
    if (!a) return 0;
    if (a->state != E1_GPU_ACTIVE || a->gpu_completed_rows != a->rows)
        return e1_iq2_invalid(a);
    a->final_gpu_rows = a->rows;
    a->state = E1_DONE_GPU;
    return 1;
}

/* Call only AFTER successful CPU completion. Fallback recomputes the entire
 * operation, not just the uncompleted rows. CPU failure must not call this. */
static inline int e1_iq2_finish_cpu(e1_iq2_account *a) {
    if (!a) return 0;
    if (a->state != E1_CPU_REQUIRED) return e1_iq2_invalid(a);
    a->final_cpu_rows = a->rows;
    a->state = E1_DONE_CPU;
    return 1;
}

static inline int e1_iq2_valid_final(const e1_iq2_account *a) {
    if (!a || a->phase < E1_PHASE_PREFILL || a->phase > E1_PHASE_VERIFY ||
        !a->rows || a->gpu_completed_rows > a->rows) return 0;
    if (a->state == E1_DONE_GPU)
        return a->reason == E1_REASON_NONE &&
               a->gpu_completed_rows == a->rows &&
               a->final_gpu_rows == a->rows && !a->final_cpu_rows;
    if (a->state == E1_DONE_CPU)
        return a->reason >= E1_REASON_DISABLED &&
               a->reason <= E1_REASON_FAILURE_UNKNOWN &&
               (a->reason > E1_REASON_BACKEND || !a->gpu_completed_rows) &&
               !a->final_gpu_rows && a->final_cpu_rows == a->rows;
    return 0;
}

/* ---- C30e E1 v2: one logical operation with explicit dispositions --------
 *
 * Additive to the legacy e1_iq2_account above, whose units and validity rules
 * are retained for historical evidence. A v2 record is opened at operation
 * entry, folds typed backend observations at the real commit/wait/copy
 * boundaries, and is finalized at the caller's existing settlement point.
 * Every addition is overflow-checked and an invalid transition poisons the
 * record; incomplete evidence keeps an explicit unresolved remainder rather
 * than inventing a zero. These helpers observe nothing themselves.
 */
typedef enum {
    E1_V2_SLICE_UNRESOLVED = 0, E1_V2_SLICE_CONSUMED, E1_V2_SLICE_DISCARDED,
    E1_V2_SLICE_PUBLISHED_UNRESOLVED
} e1_v2_slice_disposition;

/* Plain-C observation, mapped from the private backend result. A submission
 * covers one command and the specified output slice; 0/1/2 are
 * unknown/not-submitted/submitted; terminal 0/1/2/3 is
 * unknown/Completed/Error/other; publication 0/1/2 is
 * unknown/published/not-published. A test override never changes observed. */
typedef struct {
    unsigned submission, observed_terminal, effective_terminal, publication, injected;
    uint64_t covered_units;
} e1_v2_observation;

typedef struct {
    e1_v2_observation observation;
    e1_reason reason;
} e1_v2_command;
typedef struct {
    uintptr_t begin, end; /* actual caller output interval, not a synthetic index */
    uint64_t units;
    unsigned command;     /* index in commands[] */
    e1_v2_slice_disposition disposition;
} e1_v2_slice;
enum { E1_V2_MAX_COMMANDS = 256, E1_V2_MAX_SLICES = 256 };

typedef struct {
    e1_phase phase;
    e1_reason reason;
    uint64_t units;
    uint64_t submitted_units, completed_units, error_units, unknown_units;
    uint64_t submission_unknown_units;
    uint64_t published_units, completed_unpublished_units, publication_unknown_units;
    uint64_t consumed_units, discarded_units, published_unresolved_units;
    uint64_t cpu_units, cpu_recomputed_units, cpu_direct_units;
    uint64_t submitted_commands, completed_commands, error_commands, unknown_commands;
    uint64_t injected_commands, submission_unknown_commands;
    unsigned command_count, slice_count;
    e1_v2_command commands[E1_V2_MAX_COMMANDS];
    e1_v2_slice slices[E1_V2_MAX_SLICES];
    int finalized, valid;
} e1_iq2_op_v2;

static inline int e1_v2_add(uint64_t *dst, uint64_t v) {
    if (!dst || v > UINT64_MAX - *dst) { if (dst) *dst = 0; return 0; }
    *dst += v;
    return 1;
}
static inline int e1_v2_invalid(e1_iq2_op_v2 *op) {
    if (op) { op->valid = 0; op->finalized = 1; }
    return 0;
}
static inline int e1_iq2_op_v2_init(e1_iq2_op_v2 *op, e1_phase phase, uint64_t units) {
    if (!op || !units || phase < E1_PHASE_PREFILL || phase > E1_PHASE_VERIFY) return 0;
    /* The command/slice arrays are written before reading up to their counts.
     * Do not clear 18 KiB on every tiny operation; reset only the scalar
     * prefix and the trailing state flags. */
    memset(op, 0, offsetof(e1_iq2_op_v2, commands));
    op->finalized = 0; op->valid = 1;
    op->phase = phase; op->units = units;
    return 1;
}
/* Fold one command observation. Repeated physical attempts may exceed logical
 * demand; final selected slices are reconciled separately. */
static inline int e1_iq2_op_v2_observe(e1_iq2_op_v2 *op, const e1_v2_observation *o,
                                       e1_reason reason) {
    if (!op || !o || !op->valid || op->finalized) return e1_v2_invalid(op);
    if (op->command_count == E1_V2_MAX_COMMANDS) return e1_v2_invalid(op);
    if (o->submission > 2 || o->observed_terminal > 3 ||
        o->effective_terminal > 3 || o->publication > 2 || o->injected > 1)
        return e1_v2_invalid(op);
    if (o->submission == 1) {
        if (o->observed_terminal || o->effective_terminal ||
            o->publication || o->injected || o->covered_units)
            return e1_v2_invalid(op);
    } else if (o->submission == 0) {
        if (o->observed_terminal || o->effective_terminal || o->publication ||
            o->injected || !o->covered_units ||
            !e1_v2_add(&op->submission_unknown_commands, 1) ||
            !e1_v2_add(&op->submission_unknown_units, o->covered_units) ||
            !e1_v2_add(&op->unknown_units, o->covered_units))
            return e1_v2_invalid(op);
    } else {
        if (!o->covered_units ||
            !e1_v2_add(&op->submitted_units, o->covered_units) ||
            !e1_v2_add(&op->submitted_commands, 1))
            return e1_v2_invalid(op);
        if (o->injected && (o->observed_terminal != 1 ||
                            o->effective_terminal != 2 ||
                            !e1_v2_add(&op->injected_commands, 1)))
            return e1_v2_invalid(op);
        if (!o->injected && o->observed_terminal && o->effective_terminal &&
            o->observed_terminal != o->effective_terminal)
            return e1_v2_invalid(op);
        if (o->observed_terminal == 1) {
            if (!e1_v2_add(&op->completed_units, o->covered_units) ||
                !e1_v2_add(&op->completed_commands, 1)) return e1_v2_invalid(op);
            if (o->publication == 1) {
                if (o->effective_terminal != 1 ||
                    !e1_v2_add(&op->published_units, o->covered_units))
                    return e1_v2_invalid(op);
            } else if (o->publication == 2) {
                if (!e1_v2_add(&op->completed_unpublished_units, o->covered_units))
                    return e1_v2_invalid(op);
            } else if (!e1_v2_add(&op->publication_unknown_units, o->covered_units))
                return e1_v2_invalid(op);
        } else if (o->observed_terminal == 2) {
            if (o->publication == 1 ||
                !e1_v2_add(&op->error_units, o->covered_units) ||
                !e1_v2_add(&op->error_commands, 1)) return e1_v2_invalid(op);
        } else {
            if (o->publication == 1 ||
                !e1_v2_add(&op->unknown_units, o->covered_units) ||
                !e1_v2_add(&op->unknown_commands, 1)) return e1_v2_invalid(op);
        }
    }
    if (reason > op->reason) op->reason = reason;
    op->commands[op->command_count++] = (e1_v2_command){*o, reason};
    return 1;
}
/* A published slice belongs to the most recent command and to an actual
 * disjoint caller output interval. Copies which failed before publication
 * never create a slice. Reject overlapping host output, even when total
 * published units happen to reconcile. */
static inline int e1_iq2_op_v2_publish_slice(e1_iq2_op_v2 *op, const void *out,
                                              uint64_t units, size_t element_bytes) {
    if (!op || !op->valid || op->finalized || !op->command_count ||
        op->slice_count == E1_V2_MAX_SLICES || !out || !units || !element_bytes ||
        units > SIZE_MAX / element_bytes) return e1_v2_invalid(op);
    e1_v2_command *cmd=&op->commands[op->command_count-1];
    if (cmd->observation.publication != 1) return e1_v2_invalid(op);
    uintptr_t begin=(uintptr_t)out, bytes=(uintptr_t)(units*element_bytes);
    if (bytes > UINTPTR_MAX-begin) return e1_v2_invalid(op);
    uintptr_t end=begin+bytes;
    for (unsigned i=0;i<op->slice_count;i++)
        if (begin < op->slices[i].end && op->slices[i].begin < end)
            return e1_v2_invalid(op);
    op->slices[op->slice_count++] =
        (e1_v2_slice){begin,end,units,op->command_count-1,E1_V2_SLICE_UNRESOLVED};
    return 1;
}
/* Move published units to a consumer disposition at the real read/accept or
 * supersede boundary. Never move more than is published and unresolved. */
static inline int e1_iq2_op_v2_dispose(e1_iq2_op_v2 *op, uint64_t units,
                                       e1_v2_slice_disposition d) {
    if (!op || !op->valid || op->finalized || !units) return e1_v2_invalid(op);
    if (op->consumed_units > op->published_units ||
        op->discarded_units > op->published_units-op->consumed_units ||
        op->published_unresolved_units >
            op->published_units-op->consumed_units-op->discarded_units)
        return e1_v2_invalid(op);
    uint64_t unresolved = op->published_units - op->consumed_units - op->discarded_units -
                         op->published_unresolved_units;
    if (units > unresolved) return e1_v2_invalid(op);
    if (d == E1_V2_SLICE_CONSUMED) return e1_v2_add(&op->consumed_units, units);
    if (d == E1_V2_SLICE_DISCARDED) return e1_v2_add(&op->discarded_units, units);
    if (d == E1_V2_SLICE_PUBLISHED_UNRESOLVED)
        return e1_v2_add(&op->published_unresolved_units, units);
    return e1_v2_invalid(op);
}
static inline int e1_iq2_op_v2_dispose_slice(e1_iq2_op_v2 *op, const void *out,
                                              uint64_t units, e1_v2_slice_disposition d) {
    if (!op || !out) return e1_v2_invalid(op);
    for (unsigned i=0;i<op->slice_count;i++) {
        e1_v2_slice *s=&op->slices[i];
        if (s->begin==(uintptr_t)out && s->units==units &&
            s->disposition==E1_V2_SLICE_UNRESOLVED) {
            if (!e1_iq2_op_v2_dispose(op,units,d)) return 0;
            s->disposition=d;
            return 1;
        }
    }
    return e1_v2_invalid(op);
}
static inline int e1_iq2_op_v2_cpu_done(e1_iq2_op_v2 *op, uint64_t units) {
    if (!op || !op->valid || op->finalized || !units ||
        units != op->units || op->cpu_units) return e1_v2_invalid(op);
    if (!e1_v2_add(&op->cpu_units, units)) return e1_v2_invalid(op);
    if (op->command_count)
        return e1_v2_add(&op->cpu_recomputed_units, units);
    return e1_v2_add(&op->cpu_direct_units, units);
}
/* `complete_evidence` asserts the full partition equalities. With incomplete
 * evidence the known bins and the unresolved remainder are retained and no
 * equality is claimed. Finalization never turns an invalid record into work. */
static inline int e1_iq2_op_v2_finalize(e1_iq2_op_v2 *op, int complete_evidence) {
    if (!op || !op->valid || op->finalized) return 0;
    if (op->completed_units > op->submitted_units ||
        op->unknown_units < op->submission_unknown_units ||
        op->published_units > op->completed_units ||
        op->completed_unpublished_units > op->completed_units - op->published_units ||
        op->publication_unknown_units >
            op->completed_units - op->published_units - op->completed_unpublished_units ||
        op->consumed_units > op->published_units ||
        op->discarded_units > op->published_units - op->consumed_units ||
        op->published_unresolved_units >
            op->published_units - op->consumed_units - op->discarded_units ||
        op->cpu_units > op->units ||
        op->cpu_direct_units > op->cpu_units ||
        op->cpu_recomputed_units != op->cpu_units - op->cpu_direct_units ||
        op->error_units > op->submitted_units - op->completed_units ||
        op->unknown_units - op->submission_unknown_units >
            op->submitted_units - op->completed_units - op->error_units)
        return e1_v2_invalid(op);
    for (unsigned i=0;i<op->command_count;i++) {
        const e1_v2_command *cmd=&op->commands[i];
        uint64_t covered=cmd->observation.covered_units, slices=0;
        for (unsigned j=0;j<op->slice_count;j++)
            if (op->slices[j].command==i) {
                if (op->slices[j].units > covered-slices)
                    return e1_v2_invalid(op);
                slices+=op->slices[j].units;
            }
        if ((cmd->observation.publication==1 && slices!=covered) ||
            (cmd->observation.publication!=1 && slices))
            return e1_v2_invalid(op);
    }
    if (complete_evidence) {
        uint64_t slice_units=0;
        for (unsigned i=0;i<op->slice_count;i++) {
            if (op->slices[i].disposition==E1_V2_SLICE_UNRESOLVED ||
                !e1_v2_add(&slice_units,op->slices[i].units))
                return e1_v2_invalid(op);
        }
        if (op->completed_units != op->published_units + op->completed_unpublished_units ||
            op->submitted_units - op->completed_units - op->error_units !=
                op->unknown_units - op->submission_unknown_units ||
            op->published_units != op->consumed_units + op->discarded_units ||
            op->submission_unknown_commands || op->unknown_commands ||
            op->publication_unknown_units || op->published_unresolved_units ||
            slice_units != op->published_units ||
            op->cpu_units > op->units ||
            op->consumed_units != op->units - op->cpu_units)
            return e1_v2_invalid(op);
    }
    op->finalized = 1;
    return 1;
}
#endif
