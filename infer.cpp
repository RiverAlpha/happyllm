#include <iostream>
#include <cmath>
#include <cstdint>
#include <cstdlib> // 需要用到 rand()
#include <string.h>
#include <locale.h>
#include <stdlib.h>

// 跨平台宏定义
#ifdef _WIN32
    #include <windows.h>
    #include <stdio.h>
#else
    #include <fcntl.h>
    #include <sys/mman.h>
    #include <sys/stat.h>
    #include <unistd.h>
#endif

using namespace std;

// 1. 模型配置结构体 (严格对应你的导出参数)
struct Config {
    //词嵌入维度
    int dim = 768;
    int n_layers = 12;
    //Q是K,V的两倍，
    int n_heads = 16;
    int n_kv_heads = 8;
    int vocab_size = 6144;
    int max_seq_len = 512;
    int hidden_dim = 2048; // 从日志中确认的隐藏层维度
};

// 2. 模型权重指针大本营
struct TransformerWeights {
    // 词表嵌入层
    float* token_embedding_table;
    
    // 注意：用指针数组来存储每一层的起始地址
    float* wq[12];
    float* wk[12];
    float* wv[12];
    float* wo[12];
    
    float* w1[12]; // gate_proj
    float* w2[12]; // down_proj
    float* w3[12]; // up_proj
    
    float* rms_att_weight[12]; // attention_norm
    float* rms_ffn_weight[12]; // ffn_norm
    
    // 最后的全局归一化和输出分类头
    float* rms_final_weight;
    float* wcls; 
};

// ---------------------------------------------------------
// 分词器结构体
// ---------------------------------------------------------
struct Tokenizer {
    int vocab_size;
    char** vocab; // 一个巨大的字符串数组，按 Token ID 顺序存放
};

// ---------------------------------------------------------
// 加载二进制词表文件
// ---------------------------------------------------------
void build_tokenizer(Tokenizer* t, const char* tokenizer_path, int vocab_size) {
    t->vocab_size = vocab_size;
    // 分配 6144 个字符串指针
    t->vocab = (char**)malloc(vocab_size * sizeof(char*));

    // 以纯二进制模式打开词表文件
    FILE* file = fopen(tokenizer_path, "rb");
    if (!file) {
        printf("【报错】找不到分词器文件 %s\n", tokenizer_path);
        exit(1);
    }

    for (int i = 0; i < vocab_size; i++) {
        int len;
        // 1. 读取当前单词的长度
        if (fread(&len, sizeof(int), 1, file) != 1) {
            printf("读取词表长度失败，Token ID: %d\n", i);
            exit(1);
        }

        // 2. 为字符串分配内存（+1 是为了给 C 语言字符串留一个 '\0' 结尾）
        t->vocab[i] = (char*)malloc(len + 1);
        
        // 3. 读取真正的字符串内容
        fread(t->vocab[i], 1, len, file);
        t->vocab[i][len] = '\0'; // 强行加上字符串结束符
    }
    
    fclose(file);
    printf("分词器加载完毕，共加载 %d 个词汇！\n", vocab_size);
}

// 3. 跨平台内存映射与权重加载函数
void load_weights(const char* filename, Config* config, TransformerWeights* weights) {
    float* data_ptr = nullptr;
    size_t file_size = 0;

#ifdef _WIN32
    // --- Windows 内存映射 ---
    HANDLE hFile = CreateFileA(filename, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (hFile == INVALID_HANDLE_VALUE) {
        printf("加载失败: 找不到文件 %s\n", filename);
        exit(1);
    }
    LARGE_INTEGER size;
    GetFileSizeEx(hFile, &size);
    file_size = size.QuadPart;

    HANDLE hMapping = CreateFileMappingA(hFile, NULL, PAGE_READONLY, 0, 0, NULL);
    if (hMapping == NULL) {
        printf("Windows 建立文件映射对象失败！\n");
        exit(1);
    }
    data_ptr = (float*)MapViewOfFile(hMapping, FILE_MAP_READ, 0, 0, 0);
    if (data_ptr == NULL) {
        printf("Windows 内存映射失败！\n");
        exit(1);
    }
#else
    // --- Linux / 树莓派 内存映射 ---
    /*
    这是什么： struct stat 是 Linux 系统自带的一个标准结构体，专门用来存放文件的各种“元数据”（Metadata），比如文件的创建时间、拥有者，以及我们最关心的——文件大小（字节数）。

    它是怎么工作的： 我们声明了一个空的结构体 sb。然后调用 fstat(fd, &sb)。这里的 fstat 是一个系统调用（System Call），它会命令操作系统去查硬盘的文件分配表，把文件的所有详细信息填入到 sb 这个结构体里。

    最终目的： 我们只需要其中的一个属性：sb.st_size。这让我们极其精确地拿到了 349252608 这个数字（即 333MB 的字节数），为接下来的内存分配定好边界。
    */
    int fd = open(filename, O_RDONLY);
    if (fd == -1) {
        printf("加载失败: 找不到文件 %s\n", filename);
        exit(1);
    }
    struct stat sb;
    if (fstat(fd, &sb) == -1) {
        printf("获取文件状态失败\n");
        exit(1);
    }
    file_size = sb.st_size;

    /*
    mmap（Memory Mapped Files，内存映射文件）并没有去硬盘上拷贝数据！它只是在操作系统的**虚拟内存（Virtual Memory）**空间里，划出了一块 333MB 的区域，并且对这块区域施加了一个“魔法”——将这块虚拟内存地址，直接与硬盘上 .bin 文件的物理位置绑定。
    */
    data_ptr = (float*)mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (data_ptr == MAP_FAILED) {
        printf("Linux mmap 内存映射失败！\n");
        exit(1);
    }
#endif

    printf("成功映射二进制文件，大小: %zu 字节\n", file_size);

    // ==============================================================
    // 开始切分内存地盘！严格按照你的 Python 日志顺序和 Size 分配
    // ==============================================================
    float* ptr = data_ptr;

    // 1. tok_embeddings.weight | Size: 4718592
    // tok_embeddings.weight = (vocab_size,dim)
    weights->token_embedding_table = ptr;
    ptr += config->vocab_size * config->dim;

    // 单个头的大小
    int head_size = config->dim / config->n_heads; // 768 / 16 = 48

    // 2. 遍历 12 层进行层级切分
    for (int i = 0; i < config->n_layers; ++i) {
        // layers.i.attention.wq.weight | Size: 589824
        weights->wq[i] = ptr;
        ptr += config->dim * config->dim;

        // layers.i.attention.wk.weight | Size: 294912
        weights->wk[i] = ptr;
        ptr += config->n_kv_heads * head_size * config->dim;

        // layers.i.attention.wv.weight | Size: 294912
        weights->wv[i] = ptr;
        ptr += config->n_kv_heads * head_size * config->dim;

        // layers.i.attention.wo.weight | Size: 589824
        weights->wo[i] = ptr;
        ptr += config->dim * config->dim;

        // layers.i.feed_forward.w1.weight | Size: 1572864
        weights->w1[i] = ptr;
        ptr += config->hidden_dim * config->dim;

        // layers.i.feed_forward.w2.weight | Size: 1572864
        weights->w2[i] = ptr;
        ptr += config->dim * config->hidden_dim;

        // layers.i.feed_forward.w3.weight | Size: 1572864
        weights->w3[i] = ptr;
        ptr += config->hidden_dim * config->dim;

        // layers.i.attention_norm.weight | Size: 768
        weights->rms_att_weight[i] = ptr;
        ptr += config->dim;

        // layers.i.ffn_norm.weight | Size: 768
        weights->rms_ffn_weight[i] = ptr;
        ptr += config->dim;
    }

    // 3. norm.weight | Size: 768
    weights->rms_final_weight = ptr;
    ptr += config->dim;

    // 4. output.weight | Size: 4718592
    weights->wcls = ptr;
    ptr += config->vocab_size * config->dim;

    // 校验：映射的指针跨度是否和文件总大小完美吻合
    size_t calculated_size = (ptr - data_ptr) * sizeof(float);
    if (calculated_size != file_size) {
        printf("【警告】计算的指针偏移量 (%zu) 与实际文件大小 (%zu) 不符！\n", calculated_size, file_size);
        printf("请检查配置参数或 Python 导出脚本是否有遗漏。\n");
    } else {
        printf("【成功】指针偏移量与文件大小完美吻合！\n");
    }
}

// 算子 1：矩阵乘向量 (GEMV)
void matmul(float* xout, float* x, float* w, int n, int d) {
    // 遍历矩阵的每一行
    for (int i = 0; i < n; i++) {
        float val = 0.0f;
        // 拿到当前行在内存中的起始指针
        float* w_row = w + i * d; 
        
        // 向量点积：当前行与输入向量 x 的对应元素相乘并求和
        for (int j = 0; j < d; j++) {
            val += w_row[j] * x[j];
        }
        xout[i] = val; // 存入输出
    }
}

// 算子 2：RMSNorm 归一化
void rmsnorm(float* o, float* x, float* weight, int size) {
    // 1. 求平方和 (Sum of Squares)
    float ss = 0.0f;
    for (int j = 0; j < size; j++) {
        ss += x[j] * x[j];
    }
    
    // 2. 求均方 (均值)
    ss /= size;
    
    // 3. 加上 epsilon 防除零 (Llama 默认通常是 1e-5)
    ss += 1e-5f;
    
    // 4. 开根号并求倒数
    ss = 1.0f / sqrtf(ss);
    
    // 5. 归一化并乘上权重 (Scaling)
    for (int j = 0; j < size; j++) {
        o[j] = weight[j] * (ss * x[j]);
    }
}

// 算子 3：Softmax (带防溢出机制)
void softmax(float* x, int size) {
    // 1. 找最大值 (防指数爆炸溢出)
    float max_val = x[0];
    for (int i = 1; i < size; i++) {
        if (x[i] > max_val) {
            max_val = x[i];
        }
    }
    
    // 2. 减去最大值后求 exp()，并累加求和
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }
    
    // 3. 归一化为概率 (总和为 1.0)
    for (int i = 0; i < size; i++) {
        x[i] /= sum;
    }
}

// 4. 运行时状态缓冲区 (存放前向传播过程中的激活值)
struct RunState {
    // 1. 单个词的中间特征向量
    float* x;      // 当前词的特征输入 (dim,)
    float* xb;     // 残差分支的缓冲 (dim,)
    float* xb2;    // 另一个通用缓冲 (dim,)
    
    // 2. SwiGLU MLP 专用的巨型缓冲
    float* hb;     // 门控/隐藏层缓冲 (hidden_dim,)
    float* hb2;    // 向上映射缓冲 (hidden_dim,)
    
    // 3. 注意力机制的 QKV 缓冲
    float* q;      // 当前词的 Query (dim,)
    float* k;      // 当前词的 Key (n_kv_heads * head_size,)
    float* v;      // 当前词的 Value (n_kv_heads * head_size,)
    float* att;    // 注意力打分矩阵缓冲 (n_heads * max_seq_len,)
    
    // 4. 最终输出的词表概率分布
    float* logits; // 分类头输出 (vocab_size,)
    
    // 5. 终极杀器：KV Cache 缓存池！
    // 形状: [n_layers, max_seq_len, n_kv_heads * head_size]
    float* key_cache;
    float* value_cache;
};

void malloc_run_state(RunState* s, Config* config) {
    // 提前算好各种维度的大小
    int kv_dim = (config->dim * config->n_kv_heads) / config->n_heads; // 等于 n_kv_heads * head_size
    
    // 1. 分配单步特征缓冲
    s->x = (float*)calloc(config->dim, sizeof(float));
    s->xb = (float*)calloc(config->dim, sizeof(float));
    s->xb2 = (float*)calloc(config->dim, sizeof(float));
    
    // 2. 分配 MLP 缓冲
    s->hb = (float*)calloc(config->hidden_dim, sizeof(float));
    s->hb2 = (float*)calloc(config->hidden_dim, sizeof(float));
    
    // 3. 分配 QKV 及 Attention 缓冲
    s->q = (float*)calloc(config->dim, sizeof(float));
    s->k = (float*)calloc(kv_dim, sizeof(float));
    s->v = (float*)calloc(kv_dim, sizeof(float));
    s->att = (float*)calloc(config->n_heads * config->max_seq_len, sizeof(float));
    
    // 4. 分配 Logits 缓冲
    s->logits = (float*)calloc(config->vocab_size, sizeof(float));
    
    // 5. 分配全局 KV Cache (这个最吃内存！)
    int kv_cache_size = config->n_layers * config->max_seq_len * kv_dim;
    s->key_cache = (float*)calloc(kv_cache_size, sizeof(float));
    s->value_cache = (float*)calloc(kv_cache_size, sizeof(float));
    
    if (!s->key_cache || !s->value_cache) {
        printf("KV Cache 内存分配失败！内存不足！\n");
        exit(1);
    }
    
    printf("运行时工作区 (RunState) 内存分配完毕，全部清零！\n");
}

// 根据概率分布掷骰子 (CDF 累积分布函数采样)
int sample(float* probabilities, int n) {
    // 生成一个 0.0 到 1.0 之间的随机小数
    float r = (float)rand() / (float)RAND_MAX;
    float cdf = 0.0f;
    for (int i = 0; i < n; i++) {
        cdf += probabilities[i];
        if (r < cdf) {
            return i;
        }
    }
    return n - 1; // 兜底防越界
}

// 选出数组中最大值的索引 (Token ID)
int argmax(float* probabilities, int n) {
    int max_i = 0;
    float max_p = probabilities[0];
    for (int i = 1; i < n; i++) {
        if (probabilities[i] > max_p) {
            max_i = i;
            max_p = probabilities[i];
        }
    }
    return max_i;
}



// =========================================================================
// 大模型的核心引擎：前向传播 (Forward Pass)
// 输入: token (当前词ID), pos (当前处于句子中的第几个位置)
// 输出: logits (包含了下一个词所有可能的概率分布的数组指针)
// =========================================================================
float* forward(int token, int pos, Config* p, RunState* s, TransformerWeights* w) {
    
    // 一些关键的尺寸常量
    int dim = p->dim;
    int hidden_dim = p->hidden_dim;
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    int kv_mul = p->n_heads / p->n_kv_heads; // GQA 组头共享比例
    int head_size = dim / p->n_heads;

    // ---------------------------------------------------------------------
    // 1. 查表：词嵌入 (Token Embedding)
    // ---------------------------------------------------------------------
    // 把当前 token 的那一排权重直接拷贝进工作台 s->x
    //token_embedding_table 是根据词索引顺序排列的对应索引词的词嵌入向量头指针，想要查词索引对应的词嵌入向量直接加偏置就行了
    float* content_row = w->token_embedding_table + token * dim;
    for (int i = 0; i < dim; i++) {
        s->x[i] = content_row[i];
    }
    //s->x数据装载

    // ---------------------------------------------------------------------
    // 2. Transformer 核心多层堆叠 (12 层大循环！)
    // ---------------------------------------------------------------------
    for (int l = 0; l < p->n_layers; l++) {

        // --- A. Attention 前的 RMSNorm ---
        rmsnorm(s->xb, s->x, w->rms_att_weight[l], dim);

        // --- B. Q, K, V 线性映射 ---
        matmul(s->q, s->xb, w->wq[l], dim, dim);
        matmul(s->k, s->xb, w->wk[l], kv_dim, dim);
        matmul(s->v, s->xb, w->wv[l], kv_dim, dim);

        // --- C. RoPE 旋转位置编码 ---
        for (int i = 0; i < dim; i+=2) {
            //注意：尽管此时q比K长，但是通过取余的操作后面的长出的部分分映射到的相同的频率基数上去了
            int head_dim = i % head_size;
            float freq = 1.0f / powf(10000.0f, (float)head_dim / (float)head_size);
            float val = pos * freq;
            float fcr = cosf(val);
            float fci = sinf(val);
            // 旋转 Q
            int roff = i;
            float q0 = s->q[roff];
            float q1 = s->q[roff + 1];
            s->q[roff]   = q0 * fcr - q1 * fci;
            s->q[roff+1] = q0 * fci + q1 * fcr;
            // 旋转 K (注意 K 的维度可能比 Q 小)
            if (i < kv_dim) {
                float k0 = s->k[roff];
                float k1 = s->k[roff + 1];
                s->k[roff]   = k0 * fcr - k1 * fci;
                s->k[roff+1] = k0 * fci + k1 * fcr;
            }
        }

        // --- D. 写入 KV Cache ---
        // 算出当前层 l、当前位置 pos 在大缓存池里的物理偏移量
        int loff = l * p->max_seq_len * kv_dim;
        // 计算偏移量
        //初始化了12层的cache空间，但是一个字的cache贯穿12层，每一个字的cache都需要在每一层存储自己的值
        // s->key_cache + loff 找楼层，pos * kv_dim找自己这个位置的字的cache门牌号
        float* key_cache_row = s->key_cache + loff + pos * kv_dim;
        float* value_cache_row = s->value_cache + loff + pos * kv_dim;
        // 写入值
        for (int i = 0; i < kv_dim; i++) {
            key_cache_row[i] = s->k[i];
            value_cache_row[i] = s->v[i];
        }

        // --- E. 多头注意力机制 (Multi-Head Attention) ---
        // 对刚刚写好的q,k，v进行分割头并计算分数
        for (int h = 0; h < p->n_heads; h++) {
            // 当前头的 Q 指针
            float* q = s->q + h * head_size;
            // 对应的 K, V 头的索引 (GQA)
            float* att = s->att + h * p->max_seq_len;
            
            // 遍历所有历史位置 (从 0 到 pos) 计算打分
            for (int t = 0; t <= pos; t++) {
                float* k = s->key_cache + loff + t * kv_dim + (h / kv_mul) * head_size;
                float score = 0.0f;
                for (int i = 0; i < head_size; i++) {
                    score += q[i] * k[i];
                }
                score /= sqrtf(head_size); // 拯救方差的 sqrt(d)
                att[t] = score;
            }

            // Softmax 归一化注意力权重
            softmax(att, pos + 1);

            // 拿权重去加权求和 V
            float* xb2 = s->xb2 + h * head_size;
            // 初始化为 0
            for (int i = 0; i < head_size; i++) xb2[i] = 0.0f;
            
            for (int t = 0; t <= pos; t++) { 
                float* v = s->value_cache + loff + t * kv_dim + (h / kv_mul) * head_size;
                float a = att[t];
                for (int i = 0; i < head_size; i++) {
                    xb2[i] += a * v[i];
                }
            }
        }

        // --- F. Attention 输出投影与残差相加 ---
        matmul(s->xb, s->xb2, w->wo[l], dim, dim);
        for (int i = 0; i < dim; i++) {
            s->x[i] += s->xb[i]; // 第一处残差相加
        }

        // --- G. FFN 前的 RMSNorm ---
        rmsnorm(s->xb, s->x, w->rms_ffn_weight[l], dim);

        // --- H. SwiGLU 前馈网络 (MLP) ---
        matmul(s->hb, s->xb, w->w1[l], hidden_dim, dim); // Gate
        matmul(s->hb2, s->xb, w->w3[l], hidden_dim, dim); // Up
        
        // SiLU 激活函数: x / (1 + exp(-x))
        for (int i = 0; i < hidden_dim; i++) {
            float val = s->hb[i];
            val *= (1.0f / (1.0f + expf(-val)));
            s->hb[i] = val * s->hb2[i]; // 逐元素相乘
        }
        
        matmul(s->xb, s->hb, w->w2[l], dim, hidden_dim); // Down投影

        // --- I. 最终残差相加 ---
        for (int i = 0; i < dim; i++) {
            s->x[i] += s->xb[i]; // 第二处残差相加
        }
    }

    // ---------------------------------------------------------------------
    // 3. 最后的输出处理 (LM Head)
    // ---------------------------------------------------------------------
    rmsnorm(s->x, s->x, w->rms_final_weight, dim); // 全局最后一次 RMSNorm
    matmul(s->logits, s->x, w->wcls, p->vocab_size, dim); // 映射到词表概率分布

    return s->logits; // 终于，我们拿到了下一个词的线索！
}


// 将用户输入的字符串文本，编码成 Token ID 数组
void encode(Tokenizer* t, const char* text, int* prompt_tokens, int* n_tokens) {
    *n_tokens = 0;
    int len = strlen(text);
    int i = 0;
    
    while (i < len) {
        int match_len = 0;
        int match_id = -1;
        
        // 暴力遍历整个词表，寻找能匹配上的最长前缀
        for (int j = 0; j < t->vocab_size; j++) {
            int vlen = strlen(t->vocab[j]);
            if (vlen == 0) continue; 
            
            // 如果能匹配上，并且比目前找到的更长
            if (vlen > match_len && i + vlen <= len) {
                if (strncmp(text + i, t->vocab[j], vlen) == 0) {
                    match_len = vlen;
                    match_id = j;
                }
            }
        }
        
        if (match_id != -1) {
            prompt_tokens[*n_tokens] = match_id;
            (*n_tokens)++;
            i += match_len; // 成功切分出一个词，指针向后移动
        } else {
            // 兜底：如果实在匹配不上（通常不会发生），强行跳过一个字节
            i++; 
        }
    }
}

// -----------------------------------------------------------------
// 主函数验证测试
// -----------------------------------------------------------------
int main() {

    #ifdef _WIN32
    // 1. 系统级：强行让底层 CMD 切换到 65001 (UTF-8)
    system("chcp 65001 > nul");
    // 2. WinAPI 级：设置控制台输出代码页
    SetConsoleOutputCP(CP_UTF8);
    // 3. C Runtime 级：强制 printf 等标准库函数使用 UTF-8 区域设置
    setlocale(LC_ALL, ".UTF8");
    SetConsoleCP(CP_UTF8); // 【新增这行】确保你在控制台输入的中文也是 UTF-8！
    #endif

    Config config;
    TransformerWeights weights;
    RunState state;
    Tokenizer tokenizer; // 实例化分词器

    // 1. 加载数据
    load_weights("llama_model.bin", &config, &weights);
    malloc_run_state(&state, &config);
    build_tokenizer(&tokenizer, "tokenizer.bin", config.vocab_size);

    // ---------------------------------------------------------
    // 交互式 Prompt 逻辑
    // ---------------------------------------------------------
    char prompt_text[1024];
    printf("\n请输入你的问题: ");
    fgets(prompt_text, sizeof(prompt_text), stdin);
    prompt_text[strcspn(prompt_text, "\r\n")] = 0; // 去除结尾的换行符

    int prompt_tokens[1024];
    int num_prompt_tokens = 0;
    
    // 假设首字符是 BOS token (ID=1)
    prompt_tokens[0] = 1; 
    num_prompt_tokens = 1;
    
    // 将用户输入编码进 prompt_tokens 数组 (从索引 1 开始存)
    //讲 我爱深度学习 通过分词表 转化为 prompt_tokens = [21 2 4 5 7 7]
    encode(&tokenizer, prompt_text, prompt_tokens + 1, &num_prompt_tokens);

    printf("\n[系统] 提示词已编码，共包含 %d 个 Token。开始思考...\n", num_prompt_tokens);
    printf("===================================\n");
    printf("[模型回答]: ");
    fflush(stdout);

    // ---------------------------------------------------------
    // 核心大循环 (融合了 Prefill 预填充 和 Decode 生成)
    // ---------------------------------------------------------
    int pos = 0;
    int next_token = prompt_tokens[0]; // 从起始词开始
    int max_generate_steps = 512;      // 设定最大生成长度
    float temperature = 0.8f;

    while (pos < max_generate_steps) {
        
        // 1. 前向传播：把当前词送入引擎，更新 KV Cache
        float* logits = forward(next_token, pos, &config, &state, &weights);

        // 2. 决定下一个词是什么？
        if (pos < num_prompt_tokens - 1) {
            // 【Prefill 阶段】：提示词还没吃完！
            // 不要去抛骰子，直接强行指定下一个词为用户输入的词
            next_token = prompt_tokens[pos + 1];
        } else {
            // 【Decode 阶段】：提示词吃完了，开始真正让模型自由发挥！
            if (temperature == 0.0f) {
                next_token = argmax(logits, config.vocab_size);
            } else {
                for (int q = 0; q < config.vocab_size; q++) logits[q] /= temperature;
                softmax(logits, config.vocab_size);
                next_token = sample(logits, config.vocab_size);
            }

            // 拿到生成的字符
            char* token_str = tokenizer.vocab[next_token];
            
            // 简单处理特殊的结束符 (假设 <|im_end|> 等特殊 token 包含 "<|im")
            if (strstr(token_str, "<|im") != NULL || next_token == 2) { 
                printf("\n\n[生成完毕，遇到停止符]");
                break; // 跳出循环！
            }

            // 打印并实时刷新
            printf("%s", token_str);
            fflush(stdout);
        }

        pos++; // 时间步前进
    }

    printf("\n===================================\n");
    return 0;
}