# tools/gate：只走 HTTP 的精度检查

被测的是一个 OpenAI completions 端点。检查拿它的答案逐 token 对一份**录制**：可信版本的答案，每个位置带 token 和前 20 个 logprob。检查脚本只需要被测的地址和录制文件，不起服务、不跑 `kern run`，参考也不用在线。参考可以是上一个验收过的 kern-serve，也可以是 vLLM / SGLang 起的同一个模型（`/tokenize` 加 `logprobs`）。

```
# 1. 对可信端点录一次（逐条单发；Qwen3.8-27B 单卡约 10 分钟）
python3 tools/gate/record.py --url http://127.0.0.1:8000 --corpus <若干文本文件> --out ref.json.gz
# 2. 重启可信端点（干净的 prefix 缓存），用同一套请求量它自己的噪声，写回录制；跑几个种子、两档都跑
python3 tools/gate/check.py --url http://127.0.0.1:8000 --record ref.json.gz --out cal/ --calibrate --tier full --seed 1
#    （kern-serve 可以让 score.py 每次重启：score.py ... --calibrate --tier full --seeds 1 2 3 -- trusted.json）
# 3. 检查被测端点
python3 tools/gate/check.py --url http://127.0.0.1:8001 --record ref.json.gz --out out/ --tier fast \
    --manifest candidate.json [--exact] [--fail-fast]
```

## 推哪些状态

请求按从便宜到贵排，`fast` 到第 6 步为止，`full` 全跑：

1. 短 prompt 单发（manifest 里出现的小整数 ±1）；
2. 并发阶梯：每个 batch 分档 n 和 n+1（`full` 再加 manifest 里 ≤ max_seqs 的整数）；
3. churn：2 × 状态槽数条不同的 prompt，填满再轮转，然后重发 pool 和 1–3 token 的 prompt；
4. 前缀续算：同一条再发一次、第二轮（prompt + 答案 + 追问）；
5. 一个 chunk 以内的长度：manifest 整数 ±1，全部（不按种子抽：一个只在某个常量上出错的 bug，抽样就成了抽奖）；
6. 每个种子从 64 条 pool prompt 里抽 48 条逐条单发、比完整的 64 个 token：约 3,000 个单发位置，数值改动主要靠这一步判；
7. 跨 chunk：chunk+1、2·chunk+1、32769，加 4 个 manifest 里 (chunk, 65536] 的整数（`fast` 不覆盖超过一个 chunk 的常量）；
8. 16K 长 prompt 和 16 条 decode 同时跑；
9. 录制里最长的上下文。

`--manifest` 给出被测 manifest 时，它的常量、launch 参数、grid、pack 字段里的整数都会被拿来当长度和并发数（历史 bug 多半卡在写死的数上）。录制要覆盖这些长度：录制时给 `--manifest` 的整数（±1）各有一条自己的录制，检查时冷启动单发，按单发判。其余长度靠续写：每条长度录制生成 24 个 token，"前缀 + 参考答案的前 j 个 token"就是长 L+j 的 prompt，答案从第 j 个位置开始比（至少比 8 个），按负载判（录制在这里是 decode，被测是 prefill）。一个 chunk 加一页以内每 16 个 token 起一条，所以这一段内任何长度都有答案；更长的部分只录 1024 的倍数、2 的幂及其 3/2 倍附近的长度。检查要打的长度录制里没有时，判 FAIL 并提示用 `record.py --lengths N` 重录，不会悄悄跳过。

## 怎么判

- **token 不同**：只看第一个不同的位置。被测给出的 token 在录制那个位置的前 20 里，且分数比录制选中的 token 低不超过这个位置的平局界，算平局放过（这条请求之后的部分不再比）；不在前 20 里或低得更多，判 FAIL。平局界 = `tie` + (1 + budget) × 该位置的 slack：
  - `tie` 是校准时重放出现过的最大平局差距乘以 1.5。录制里只有 log-softmax，没有 logit 的绝对值，所以没法照搬"4 个 bf16 ULP"的规则。
  - slack 按（录制条目，位置）记：校准时重放把录制 token 对第二名的领先量吃掉了多少（用重放自己的前 20 算）。有的位置单发时领先 0.9 nats，在大 batch 下干净版本自己就只剩一两格；这种位置靠单发的差距判会误报。校准时并发阶梯用全部 pool prompt，保证这些位置都量到；没量到的位置 slack 为 0。
- **token 相同**：比较每个位置选中 token 的 logprob 和录制的差值（漂移）。判定用全部位置的平均值，不看单个位置的最大值：bf16 logits 在 16–32 之间时一格是 0.125，单个位置跳一两格属于正常。
  - 并发下的答案：平均漂移不能比参考自己在同样几个阶段、同样负载下的平均漂移多出 3 个标准误（`--sigmas`）。
  - 单发的答案：和录制数值一致的构建会逐位相同；改了数值的构建，平均漂移不能超过参考在负载下的平均漂移。也就是说，一次数值改动允许的偏差，等于组批本身就会造成的偏差。
  - 每条并发下的答案（≥8 个 token）还单独判一次：它的平均漂移不能超过 1.5 × (1 + budget) × 校准重放里同一条请求平均漂移的最大值（重放值低于 0.01 按 0.01 算；没重放过的请求用全体最大值）。这条余量不大，是辅助。
  - 每个阶段结束都判一次，所以漂移 FAIL 也有抓到的时间。
  - prefill 侧数值一有改动（哪怕 ×1.003），单发漂移就先跳一个和负载噪声一样大的台阶，3% 以内的改动都埋在这个台阶里，区分不开；这是 bf16 的刻度决定的。所以"合法改动"没有一个可检查的剂量，误报只按干净版本算。
- **数值改没改，由被测自己说明**：每个阶段结束时，如果已有 ≥8 条单发答案且过半和录制逐位一致，就认定被测没改数值，之后按 `--exact` 判：单发答案有任何平局或漂移都判 FAIL（之前不一致的单发补一个 FAIL）。并发下的答案仍按预算判：干净版本自己在负载下的平均漂移跨运行的差别比一次运行内的标准误大得多，按预算 0 判会误报。只在某个长度、某个状态才走到的错，这样不会被几千个正常位置平均掉。实测干净版本和只在个别状态出错的 bug 单发几乎全部逐位一致，prefill / decode 数值改动哪怕只有 ×1.003，单发也几乎全不一致，两类之间没有中间情况。
  - `--exact` 强制按逐位一致判；`--changed` 声明数值有意改了，始终按预算判。
- 超时、HTTP 错误、长度不对，一律判 FAIL。一个请求超时就认定服务挂了，检查到此为止。
- 被测不给 logprobs（kern-serve 的 pp/dp 模式、投机解码，或第三方端点）时，自动退回只比 token：判平局只用录制里的前 20，漂移不判。`summary.json` 的 `scored` 记录有多少次比较比了分布。

## kern-serve 的 logprobs

`logprobs` / `top_logprobs`（最多 20）和 `return_tokens_as_token_ids` 在单个 scheduler（`KernScheduler`）下可用。分数取自抽 token 的那一步读的 logits 缓冲区：程序跑完后把请求的那几行拷回主机，在主机上算 log-softmax、取前 k 个、算 rank。设备上跑的 program 和不带 logprobs 时完全一样。protocol 会自动认出这个缓冲区：它是写 `tokens` 输出的那个调用的输入，形状为 `[序列数, 词表]`，且之后没有别的调用再写它。认不出来的 manifest，或投机解码 / widen 的方案，带 logprobs 的请求会被拒绝；`prompt_logprobs` 一律拒绝，因为 prefill 只对最后一行算 lm_head。

## 给检查打分

`mutants.py` 从可信的 Qwen3.8-27B manifest 生成 11 个历史 bug 类的变异（M01–M11），以及两侧 attention softmax scale 的 6 档剂量（G-dec/G-pre ×1.003…×2.0；×1.003 代表一次合法的数值改动）。`score.py` 对每个候选依次起 kern-serve、跑 check、停掉服务，记录从起服务（含加载权重）算起第几秒被抓到：

```
python3 tools/gate/mutants.py qwen3.8-27b.json mutants/
python3 tools/gate/score.py --kern-serve target/release/kern-serve --kernels <cubins> --weights <ckpt> \
    --record ref.json.gz --out score/ --gpu 0 --seeds 41 42 43 -- mutants/*.json qwen3.8-27b.json
```

单元测试：`python3 tools/gate/test_gate.py`。

## 还没做

- 噪声按阶段合并存，负载那一臂的标准误偏乐观（同一个 prompt 在一次运行里重复多次，位置不独立）。按（阶段，prompt）配对后干净对干净跨种子在 ±1.2 个标准误以内；默认预算 1.0 的余量够大，要把预算调紧之前，先把录制里的噪声改成按条目存。
- 声明改了数值（`--changed`）的构建里，只在某个长度、某个状态槽才错的 bug，漂移会被几千个正常位置平均掉，只能靠翻转和按请求的上限抓。
