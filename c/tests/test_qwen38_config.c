/* Qwen4-Exp configuration fidelity and hostile-geometry refusal. */
#define _GNU_SOURCE
#define QWEN38_NO_MAIN
#include "../qwen38.c"

#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>
#endif

#define CHECK(x) do { if(!(x)){ \
    fprintf(stderr,"%s:%d: check failed: %s\n",__FILE__,__LINE__,#x);return 1; \
} } while(0)

static const char *directory = "test_qwen38_config_tmp";
static const char *config_hc_count = "4";
static const char *config_qsa_kind = "qwen_sparse_attention";
static const char *config_mtp = "";

static int write_config(const char *hidden_act,const char *gate,
                        const char *attention_bias,const char *tie,
                        const char *rope_type,const char *norm_topk,
                        const char *partial,const char *ple_layer,
                        const char *key_dim){
    char path[256];snprintf(path,sizeof path,"%s/config.json",directory);
    FILE *file=fopen(path,"wb");if(!file)return -1;
    char gate_field[96]="";
    if(gate)snprintf(gate_field,sizeof gate_field,"\"output_gate_type\":%s,",gate);
    int written=fprintf(file,
        "{\"model_type\":\"qwen4_exp_text\","
        "\"hidden_size\":8,\"num_hidden_layers\":2,\"vocab_size\":16,"
        "\"max_position_embeddings\":128,\"eos_token_id\":2,"
        "\"hidden_act\":%s,%s"
        "\"attention_bias\":%s,\"tie_word_embeddings\":%s,"
        "\"rms_norm_eps\":0.000001,"
        "\"rope_parameters\":{\"rope_type\":%s,\"rope_theta\":10000,"
        "\"partial_rotary_factor\":%s},"
        "\"hc_count\":%s,\"hc_lowrank\":4,"
        "\"num_attention_heads\":2,\"num_key_value_heads\":1,\"head_dim\":6,"
        "\"indexer_n_heads\":1,\"indexer_kv_heads\":1,"
        "\"indexer_head_dim\":4,\"indexer_budget\":2,"
        "\"indexer_compress_ratio\":1,"
        "\"num_experts\":2,\"num_experts_per_tok\":1,"
        "\"moe_intermediate_size\":4,\"shared_expert_intermediate_size\":4,"
        "\"norm_topk_prob\":%s,"
        "\"linear_num_key_heads\":1,\"linear_num_value_heads\":1,"
        "\"linear_key_head_dim\":%s,\"linear_value_head_dim\":2,"
        "\"linear_conv_kernel_dim\":2,"
        "\"ple_embed_dim\":8,\"ple_conv_kernel_size\":2,"
        "\"ngram_size\":3,\"heads_per_ngram\":1,\"split_ngram_parts\":1,"
        "\"ple_layer_ids\":[%s],%s"
        "\"layer_types\":[\"linear_attention\",\"%s\"]}",
        hidden_act,gate_field,attention_bias,tie,rope_type,partial,
        config_hc_count,norm_topk,key_dim,ple_layer,config_mtp,config_qsa_kind);
    return written<0||fclose(file)!=0?-1:0;
}

static int valid_config(void){
    return write_config("\"silu\"","\"sigmoid\"","false","false",
                        "\"default\"","true","0.49","1","2");
}

/* Qwen4-35B-A3B with its vision tower (as coli import writes it from an mmproj): the
 * tower's rows must be the text's width, the M-RoPE sections must cover the rotary dims. */
static int write_vl_config(const char *out_hidden,const char *sections,const char *interleaved){
    char path[256];snprintf(path,sizeof path,"%s/config.json",directory);
    FILE *file=fopen(path,"wb");if(!file)return -1;
    int written=fprintf(file,
        "{\"model_type\":\"qwen4_moe\",\"image_token_id\":12,"
        "\"vision_config\":{\"depth\":2,\"hidden_size\":64,\"intermediate_size\":128,\"num_heads\":4,"
        "\"patch_size\":16,\"spatial_merge_size\":2,\"temporal_patch_size\":2,\"in_channels\":3,"
        "\"out_hidden_size\":%s,\"num_position_embeddings\":36},"
        "\"text_config\":{\"model_type\":\"qwen4_moe_text\","
        "\"hidden_size\":2048,\"num_hidden_layers\":2,\"vocab_size\":16,"
        "\"max_position_embeddings\":4096,\"eos_token_id\":2,"
        "\"hidden_act\":\"silu\",\"output_gate_type\":\"sigmoid\","
        "\"attention_bias\":false,\"tie_word_embeddings\":false,\"rms_norm_eps\":0.000001,"
        "\"rope_parameters\":{\"rope_type\":\"default\",\"rope_theta\":10000000,\"partial_rotary_factor\":0.25,"
        "\"mrope_section\":%s,\"mrope_interleaved\":%s},"
        "\"hc_count\":4,\"hc_lowrank\":4,"
        "\"num_attention_heads\":2,\"num_key_value_heads\":1,\"head_dim\":256,"
        "\"indexer_n_heads\":1,\"indexer_kv_heads\":1,\"indexer_head_dim\":64,\"indexer_budget\":2,\"indexer_compress_ratio\":1,"
        "\"num_experts\":2,\"num_experts_per_tok\":1,\"moe_intermediate_size\":4,\"shared_expert_intermediate_size\":4,"
        "\"linear_num_key_heads\":1,\"linear_num_value_heads\":1,\"linear_key_head_dim\":2,\"linear_value_head_dim\":2,\"linear_conv_kernel_dim\":2,"
        "\"ple_embed_dim\":8,\"ple_conv_kernel_size\":2,\"ngram_size\":3,\"heads_per_ngram\":1,\"split_ngram_parts\":1,\"ple_layer_ids\":[2],"
        "\"layer_types\":[\"linear_attention\",\"full_attention\"]}}",
        out_hidden,sections,interleaved);
    return written<0||fclose(file)!=0?-1:0;
}

#ifndef _WIN32
static int expect_failure(const char *hidden_act,const char *gate,
                          const char *attention_bias,const char *tie,
                          const char *rope_type,const char *norm_topk,
                          const char *partial,const char *ple_layer,
                          const char *key_dim){
    CHECK(write_config(hidden_act,gate,attention_bias,tie,rope_type,norm_topk,
                       partial,ple_layer,key_dim)==0);
    pid_t child=fork();CHECK(child>=0);
    if(!child){
        FILE *sink=fopen("/dev/null","wb");if(sink)dup2(fileno(sink),2);
        Cfg config;q38_load_cfg(&config,directory);q38_validate_cfg(&config);
        free(config.is_attn);_exit(0);
    }
    int status=0;CHECK(waitpid(child,&status,0)==child);
    CHECK(WIFEXITED(status)&&WEXITSTATUS(status)!=0);return 0;
}

static int expect_vl_failure(const char *out_hidden,const char *sections,const char *interleaved){
    CHECK(write_vl_config(out_hidden,sections,interleaved)==0);
    pid_t child=fork();CHECK(child>=0);
    if(!child){
        FILE *sink=fopen("/dev/null","wb");if(sink)dup2(fileno(sink),2);
        Cfg config;q38_load_cfg(&config,directory);q38_validate_cfg(&config);
        free(config.is_attn);_exit(0);
    }
    int status=0;CHECK(waitpid(child,&status,0)==child);
    CHECK(WIFEXITED(status)&&WEXITSTATUS(status)!=0);return 0;
}

static int expect_reference_failure(const char *document){
    pid_t child=fork();CHECK(child>=0);
    if(!child){
        FILE *sink=fopen("/dev/null","wb");if(sink)dup2(fileno(sink),2);
        char *arena=NULL;jval *root=json_parse(document,&arena);
        (void)read_reference_logits(root,1);
        json_free(root);free(arena);_exit(0);
    }
    int status=0;CHECK(waitpid(child,&status,0)==child);
    CHECK(WIFEXITED(status)&&WEXITSTATUS(status)!=0);return 0;
}

/* q38_context_total refuses (exits) past min(max_position_embeddings, QWEN38_ATTN_MAX_CTX) */
static int expect_context_refused(int max_positions,int prompt,int fresh){
    pid_t child=fork();CHECK(child>=0);
    if(!child){
        FILE *sink=fopen("/dev/null","wb");if(sink)dup2(fileno(sink),2);
        Cfg config;memset(&config,0,sizeof config);config.max_positions=max_positions;
        (void)q38_context_total(&config,prompt,fresh,"test");_exit(0);
    }
    int status=0;CHECK(waitpid(child,&status,0)==child);
    CHECK(WIFEXITED(status)&&WEXITSTATUS(status)!=0);return 0;
}
#endif

int main(void){
#ifdef _WIN32
    CHECK(_mkdir(directory)==0||errno==EEXIST);
#else
    CHECK(mkdir(directory,0700)==0||errno==EEXIST);
#endif
    CHECK(valid_config()==0);
    Cfg config;q38_load_cfg(&config,directory);q38_validate_cfg(&config);
    CHECK(config.rotary_dim==2);free(config.is_attn);
    /* the context: the model's own bound (128 here), the engine's ceiling above a larger one */
    CHECK(config.max_positions==128&&q38_context_total(&config,100,28,"test")==128);
    {
        Cfg big;memset(&big,0,sizeof big);big.max_positions=1<<21;
        CHECK(q38_context_total(&big,QWEN38_ATTN_MAX_CTX-1,1,"test")==QWEN38_ATTN_MAX_CTX);
    }
    /* Qwen4-35B-A3B: qwen4_moe_text + 1M context (1048576) + tokenizer-compat/tokenizer.json + ignore_merges */
    {
        char path[256]; snprintf(path,sizeof path,"%s/config.json",directory);
        FILE *f=fopen(path,"wb"); CHECK(f!=NULL);
        fprintf(f,
            "{\"model_type\":\"qwen4_moe\",\"text_config\":{"
            "\"model_type\":\"qwen4_moe_text\","
            "\"hidden_size\":8,\"num_hidden_layers\":2,\"vocab_size\":16,"
            "\"max_position_embeddings\":1048576,\"eos_token_id\":2,"
            "\"hidden_act\":\"silu\",\"output_gate_type\":\"sigmoid\","
            "\"attention_bias\":false,\"tie_word_embeddings\":false,"
            "\"rms_norm_eps\":0.000001,"
            "\"rope_parameters\":{\"rope_type\":\"default\",\"rope_theta\":10000000,\"partial_rotary_factor\":0.25},"
            "\"hc_count\":4,\"hc_lowrank\":4,"
            "\"num_attention_heads\":2,\"num_key_value_heads\":1,\"head_dim\":8,"
            "\"indexer_n_heads\":1,\"indexer_kv_heads\":1,\"indexer_head_dim\":4,\"indexer_budget\":2,\"indexer_compress_ratio\":1,"
            "\"num_experts\":2,\"num_experts_per_tok\":1,\"moe_intermediate_size\":4,\"shared_expert_intermediate_size\":4,"
            "\"linear_num_key_heads\":1,\"linear_num_value_heads\":1,\"linear_key_head_dim\":2,\"linear_value_head_dim\":2,\"linear_conv_kernel_dim\":2,"
            "\"ple_embed_dim\":8,\"ple_conv_kernel_size\":2,\"ngram_size\":3,\"heads_per_ngram\":1,\"split_ngram_parts\":1,\"ple_layer_ids\":[2],"
            "\"layer_types\":[\"linear_attention\",\"full_attention\"]}}");
        CHECK(fclose(f)==0);
        Cfg q4; q38_load_cfg(&q4,directory); q38_validate_cfg(&q4);
        CHECK(q4.max_positions==1048576&&q4.ple_layer==1&&q4.rotary_dim==2&&q4.norm_topk==1);
        free(q4.is_attn);
        char cdir[256], ctok[300];
        snprintf(cdir,sizeof cdir,"%s/tokenizer-compat",directory);
#ifdef _WIN32
        CHECK(_mkdir(cdir)==0||errno==EEXIST);
#else
        CHECK(mkdir(cdir,0700)==0||errno==EEXIST);
#endif
        snprintf(ctok,sizeof ctok,"%s/tokenizer.json",cdir);
        f=fopen(ctok,"wb"); CHECK(f!=NULL);
        fprintf(f,
            "{\"version\":\"1.0\",\"normalizer\":null,\"added_tokens\":[{\"id\":10,\"content\":\"<|im_end|>\",\"special\":true}],"
            "\"model\":{\"type\":\"BPE\",\"ignore_merges\":true,\"vocab\":{\"a\":1,\"b\":2,\"ab\":3},\"merges\":[]}}");
        CHECK(fclose(f)==0);
        CHECK(load_tokenizer_from_dir(directory)==0);
        CHECK(g_tok_nfc==0&&g_tok_ignore_merges==1);
        int *ids=NULL, nid=0;
        encode_text_n("ab",2,&ids,&nid);
        CHECK(nid==1&&ids[0]==3);
        free(ids); free_tokenizer();
        remove(ctok);
#ifdef _WIN32
        _rmdir(cdir);
#else
        rmdir(cdir);
#endif
    }
    {   /* the tower 2048 wide for a 2048-wide model, [11, 11, 10] over 64 rotary dims */
        CHECK(write_vl_config("2048","[11,11,10]","true")==0);
        Cfg vl;q38_load_cfg(&vl,directory);q38_validate_cfg(&vl);
        CHECK(vl.vis_depth==2&&vl.vis_out_hidden==2048&&vl.image_token==12&&vl.rotary_dim==64);
        CHECK(vl.mrope_section[0]==11&&vl.mrope_section[1]==11&&vl.mrope_section[2]==10&&vl.mrope_interleaved);
        free(vl.is_attn);
    }
    /* transformers > 5.16.1 saves the QSA layer (and the MTP head's) as indexed_attention */
    config_qsa_kind="indexed_attention";
    config_mtp="\"mtp_num_hidden_layers\":1,\"mtp\":{\"layer_types\":[\"indexed_attention\"]},";
    CHECK(valid_config()==0);
    q38_load_cfg(&config,directory);q38_validate_cfg(&config);
    CHECK(!config.is_attn[0]&&config.is_attn[1]&&config.mtp_layers==1);free(config.is_attn);
    config_qsa_kind="qwen_sparse_attention";config_mtp="";
    char *arena=NULL;jval *reference=json_parse(
        "{\"schema_version\":2,\"final_logits\":[0.0]}",&arena);
    CHECK(read_reference_logits(reference,1)!=NULL);
    json_free(reference);free(arena);

#ifndef _WIN32
    CHECK(expect_failure("\"gelu\"","\"sigmoid\"","false","false","\"default\"","true","0.49","1","2")==0);
    CHECK(expect_failure("\"silu\"","\"silu\"","false","false","\"default\"","true","0.49","1","2")==0);
    CHECK(expect_failure("\"silu\"",NULL,"false","false","\"default\"","true","0.49","1","2")==0);
    CHECK(expect_failure("\"silu\"","\"sigmoid\"","true","false","\"default\"","true","0.49","1","2")==0);
    CHECK(expect_failure("\"silu\"","\"sigmoid\"","false","true","\"default\"","true","0.49","1","2")==0);
    CHECK(expect_failure("\"silu\"","\"sigmoid\"","false","false","\"linear\"","true","0.49","1","2")==0);
    CHECK(expect_failure("\"silu\"","\"sigmoid\"","\"false\"","false","\"default\"","true","0.49","1","2")==0);
    CHECK(expect_failure("\"silu\"","\"sigmoid\"","false","false","\"default\"","\"true\"","0.49","1","2")==0);
    CHECK(write_config("\"silu\"","\"sigmoid\"","false","false",
                       "\"default\"","true","0.49","2","2")==0);
    q38_load_cfg(&config,directory);q38_validate_cfg(&config);
    CHECK(config.ple_layer==1&&config.is_attn[1]);free(config.is_attn);
    CHECK(expect_failure("\"silu\"","\"sigmoid\"","false","false","\"default\"","true","0.49","1","2147483647")==0);
    config_hc_count="1";
    CHECK(expect_failure("\"silu\"","\"sigmoid\"","false","false","\"default\"","true","0.49","1","2")==0);
    config_hc_count="4";
    CHECK(expect_vl_failure("2560","[11,11,10]","true")==0);   /* rows wider than the text */
    CHECK(expect_vl_failure("2048","[11,11,11]","true")==0);   /* 66 of 64 rotary dims */
    CHECK(expect_vl_failure("2048","[8,8,8]","true")==0);      /* 48 of 64 */
    CHECK(expect_vl_failure("2048","[11,11,10]","false")==0);  /* sectioned layout */
    CHECK(expect_vl_failure("2048","[11,11]","true")==0);      /* malformed, with a tower to rotate */
    CHECK(expect_vl_failure("2048","[11,11,-1]","true")==0);
    CHECK(expect_context_refused(128,100,29)==0);
    CHECK(expect_context_refused(262144,262144,262144)==0);   /* a 262144-position model takes no 512k request */
    CHECK(expect_context_refused(1<<21,QWEN38_ATTN_MAX_CTX,1)==0);
    CHECK(expect_reference_failure("{}")==0);
    CHECK(expect_reference_failure("{\"schema_version\":\"2\",\"final_logits\":[0]}")==0);
    CHECK(expect_reference_failure("{\"schema_version\":1.5,\"final_logits\":[0]}")==0);
    CHECK(expect_reference_failure("{\"schema_version\":3,\"final_logits\":[0]}")==0);
    CHECK(expect_reference_failure("{\"schema_version\":2}")==0);
#else
    puts("test_qwen38_config: hostile refusal subtests skipped on Windows");
#endif
    char path[256];snprintf(path,sizeof path,"%s/config.json",directory);CHECK(remove(path)==0);
#ifdef _WIN32
    CHECK(_rmdir(directory)==0);
#else
    CHECK(rmdir(directory)==0);
#endif
    puts("test_qwen38_config: strict variants, truncating RoPE, vision tower and M-RoPE, overflow refusal: ok");
    return 0;
}
