/* #3368: Inkling's control reader tells a STOP of the running request apart (2) from a
 * CANCEL (1), so the decode loops and the prompt poll end the turn through DONE. A STOP of
 * another id, or one that arrives with nothing running, is ignored and answers nothing. */
#define main inkling_main_unused
#include "../inkling.c"
#undef main

#include <assert.h>

static FILE *bytes_input(const char *text)
{
    FILE *stream=tmpfile(); assert(stream);
#ifdef _WIN32
    assert(_setmode(_fileno(stream), _O_BINARY) != -1);
#endif
    size_t size=strlen(text);
    assert(fwrite(text,1,size,stream)==size); rewind(stream); return stream;
}

static int read_one(const char *text, const char *cur_id, FILE *output)
{
    FILE *input=bytes_input(text);
    int r=serve_read_cmd(input,output,cur_id);
    assert(fgetc(input)==EOF);   /* the whole frame was consumed */
    fclose(input);
    return r;
}

int main(void)
{
    FILE *output=tmpfile(); assert(output);
    assert(read_one("STOP live\n","live",output)==2);    /* the running request: stopped */
    assert(read_one("STOP other\n","live",output)==0);   /* another id: ignored */
    assert(read_one("STOP live\n",NULL,output)==0);      /* idle: ignored */
    assert(read_one("CANCEL live\n","live",output)==1);  /* CANCEL keeps its code */
    assert(read_one("CANCEL other\n","live",output)==0);
    assert(fflush(output)==0); assert(ftell(output)==0);   /* no frame answers a STOP */
    fclose(output);
    assert(g_qn==0);
    puts("inkling STOP framing: ok");
    return 0;
}
