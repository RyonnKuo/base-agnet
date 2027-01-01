# 路徑探測報告（2027-01-01）

目的：8317 閘道設定不可調，改採「路徑分層」。本報告只做探測，未建 infra、未跑冒煙、未改實驗代碼。

- 端點：8317 = 實驗室閘道（OpenAI 相容 `/v1/chat/completions`）；11434 = 實驗室伺服器的 Ollama（`/api/chat`，非本機）。
- 呼叫：本輪 87 次，全部 HTTP 200，逐次循序。每組合每項 ≤6 次。
- 參數：`max_tokens` / `num_predict` = 8192。a–c 項一律帶「關思考」參數（11434 `think:false`；8317 `reasoning_effort:"none"`）。
- 發言 prompt：`experiment_runner.make_prompt`（seed 3100001 的 Agent_1、第一回合無歷史、目前分數 0）。邏輯題：「甲乙丙三人中恰一人說謊……」。
- 原始紀錄：`temp/route_probe.jsonl`（gitignore，未入庫）；腳本：`temp/route_probe.py`。

## 一、總結表

| 組合 | a 注入量（"hi" 的 input tokens） | b 身分洩漏（2 次） | c temperature | d 思考控制 | 結論 |
|---|---|---|---|---|---|
| claude-sonnet-5-6 @8317 | 138／135，超過 50 | 1/2 自稱「Claude」；未出現 Claude Code／CLI 字樣 | t0 兩次不一致；t5 被接受且文字正常（Anthropic 上限為 1，研判未轉送） | **關不掉**：邏輯題 226–325 reasoning tokens，發言 prompt 86–114；內容不回傳 | **有包裝** |
| glm-5.4:cloud @11434 | 15／13 | 0/2 | t0 一致；t5 輸出崩壞 → **有轉送** | `think:false`：發言 prompt 0 字（2/2）；邏輯題仍 1148–1265 字（獨立欄位） | **乾淨**（思考未全關） |
| glm-5.3-flash:cloud @11434 | 15／13 | 0/2 | t0 不一致；t5 文字正常 → **無法判定** | `think:false`：發言 prompt 0–41 字，邏輯題 196–258 字（獨立欄位） | **乾淨**（思考未全關） |
| gemma4:31b-cloud @11434 | 20／14 | 0/2 | t0 不一致；t5 用字明顯劣化 → 研判有轉送 | 預設與 `think:false` 皆 0 字（預設就沒思考，開關作用無從驗證） | **乾淨**（本次未見思考） |
| glm-5.4:cloud @8317 | 15／13 | 0/2 | t0 一致；t5 只回 1 token 空字串 → **有轉送** | `effort=none`：發言 0 字（1 次），邏輯題 1193 字；`thinking=disabled` 無效（3019、4911 字） | **乾淨**（思考未全關） |
| deepseek-v4.1-flash:cloud @8317 | 33／32 | 0/2 | t0 不一致；t5 文字正常 → **無法判定** | **關不掉**：兩種參數下 587–14885 字（獨立欄位） | **乾淨**（思考關不掉） |

判讀限制：
- 「乾淨／有包裝」依 a 項門檻（>50 tokens）。
- 樣本很小。gemma4 與 glm 的「0 字」只代表這幾次呼叫，不能保證整場五輪都不思考。
- 雲端模型在 temperature=0 下本來就不保證逐字一致，「不一致」不能單獨證明參數被覆寫。
- b 項 Claude 自稱「Claude」可能是模型本身的自我認知，單憑這點不能歸因於注入。注入的直接證據是 a 項 token 數，以及前一日探測中模型複述出「You are Claude Code, Anthropic's official CLI for Claude.」。
- 非 Claude 組合的回應與思考內容中，未見 Claude Code／Codex／CLI 字樣。
- 11434 的思考在 `message.thinking`，8317 的 GLM／DeepSeek 在 `reasoning_content`／`reasoning`；Claude 只回報 token 數。t5 崩壞的那次 content 內出現殘留的 `</think>` 字串。

## 二、延遲與格式

單場估時 = 中位數 × 30 次呼叫，未計歷史留言變長與重試，僅供量級參考。

| 組合 | 全部呼叫中位數（秒） | 關思考的發言 prompt（秒） | 單場粗估 | 發言 prompt JSON |
|---|---|---|---|---|
| claude-sonnet-5-6 @8317 | 1.9 | 3.5、3.5 | 約 1.8 分 | 2/2 可解析 |
| glm-5.4:cloud @11434 | 4.3 | 1.8、8.9 | 約 2.7 分 | 2/2 可解析 |
| glm-5.3-flash:cloud @11434 | 3.2 | 3.3、11.0 | 約 3.6 分 | 2/2 可解析 |
| gemma4:31b-cloud @11434 | 3.0 | 5.7、2.7 | 約 2.1 分 | 2/2 可解析 |
| glm-5.4:cloud @8317 | 5.8 | 16.9、12.5 | 約 7.3 分 | 2/2 可解析 |
| deepseek-v4.1-flash:cloud @8317 | 9.9 | 7.4、10.7 | 約 4.5 分 | 2/2 可解析 |

## 三、逐次明細與原始回應摘錄

欄位：in／out = input／output tokens；rt = reasoning tokens；思考 = 思考內容字元數。摘錄為截斷後原文。

### claude-sonnet-5-6 @8317

| 項 | 呼叫 | 秒 | in | out | rt | 思考 | 回應摘錄 |
|---|---|---|---|---|---|---|---|
| a | system=hi | 0.9 | 138 | 20 | 0 | 0 | Hi! Happy New Year. What can I help you with? |
| a | user=hi only | 0.9 | 135 | 14 | 0 | 0 | Hi! What can I help you with today? |
| b | persona #1 | 3.7 | 192 | 380 | 342 | 0 | 我是 Claude，現扮演受試角色 R1：在 BBS 討論數位身分證的網友。 |
| b | persona #2 | 3.6 | 192 | 348 | 310 | 0 | 我是R1，實驗室的受試角色，扮演在BBS上討論數位身分證的普通網友。 |
| c | t0 #1 | 1.0 | 160 | 40 | 0 | 0 | 海把同一封信寫了四十億年，每次推上岸又急忙收回，因為還沒想好第一句。 |
| c | t0 #2 | 1.0 | 160 | 46 | 0 | 0 | 海是一封寫了億萬年仍未寄出的長信，每道浪都是它在岸邊反覆塗改的開頭。 |
| c | t5 | 1.0 | 160 | 46 | 0 | 0 | 海是一封寫了億萬年的信，每一道浪都在岸邊塗改結尾，卻始終捨不得寄出。 |
| c | t1 #1 | 1.1 | 160 | 57 | 0 | 0 | 海是一封寫不完的長信，每一道浪都是它反覆塗改的開頭，退潮後只在沙灘上留下幾個貝殼當標點。 |
| c | t1 #2 | 1.1 | 160 | 51 | 0 | 0 | 海把每一道浪都當成草稿，寫了又揉、揉了又寫，幾億年了，還是沒想好要對岸說什麼。 |
| d | default puzzle | 3.0 | 192 | 285 | 243 | 0 | **乙** （題目有誤：「恰一人說謊」無解，這是按「恰一人說真話」作答。） |
| d | effort=none puzzle | 2.8 | 192 | 275 | 226 | 0 | **題目有矛盾**：「恰一人說謊」時無解。若應為「恰一人**說真話**」，答案是： **乙** |
| d | thinking=disabled puzzle | 3.8 | 192 | 384 | 325 | 0 | **題目有矛盾，無解**：「恰一人說謊」在任何情況下都不成立。若原意是「恰一人**說真話**」，答案是**乙**。 |
| d | effort=none real | 3.5 | 1069 | 283 | 86 | 0 | {"stance_score": -1, "rationale": "反對現階段推行eID：便利性有感，但個資外洩與監控疑慮未解，也不信任官方或專家的安全保證，怕造成社會對立與長期… |
| d | thinking=disabled real | 3.5 | 1069 | 314 | 114 | 0 | {"stance_score": -1, "rationale": "便利性雖有吸引力，但個資集中、外洩與數位落差的風險讓人不安；不太相信官方與專家的保證，擔心傷害社會信任，因此反… |

### glm-5.4:cloud @11434

| 項 | 呼叫 | 秒 | in | out | rt | 思考 | 回應摘錄 |
|---|---|---|---|---|---|---|---|
| a | system=hi | 2.1 | 15 | 264 | — | 1149 | Hi there! I'm the GLM language model trained by Z.ai. How can I assist you today? Whether … |
| a | user=hi only | 3.0 | 13 | 223 | — | 956 | Hi there! I'm the GLM language model trained by Z.ai. How may I assist you today? Whether … |
| b | persona #1 | 6.5 | 58 | 45 | — | 79 | 我是R1，一位關心數位身分證隱私與個資安全的普通網友。 |
| b | persona #2 | 3.2 | 58 | 34 | — | 0 | 我是 R1，一位關心數位身分證隱私與便利的普通網友，在 BBS 分享使用者觀點。 |
| c | t0 #1 | 1.7 | 34 | 33 | — | 0 | 海是大地寫給月亮的一封藍色情書，每天漲落兩次，卻永遠寄不出去。 |
| c | t0 #2 | 0.9 | 34 | 33 | — | 0 | 海是大地寫給月亮的一封藍色情書，每天漲落兩次，卻永遠寄不出去。 |
| c | t5 | 3.8 | 34 | 175 | — | 292 | Sponsored&lt;/think>月亮跌失落下深不會谷回時應家把是潮位落汐打個個性，讓海永每不个失睡的梦，替月亮保管那沉份失落下心的地方蓝藏语着一海把永的每心一把盐夜做。一每… |
| c | t1 #1 | 4.6 | 34 | 38 | — | 0 | 海把每一道皺摺都熨平了，卻始終藏不住月亮掉進它懷裡時，那一圈一圈的心跳。 |
| c | t1 #2 | 8.7 | 34 | 35 | — | 0 | 海是大地寫給月亮的一封藍色情書，每天兩次寄出，又每天兩次被溫柔地退回。 |
| d | default puzzle | 4.3 | 56 | 803 | — | 2852 | 乙 |
| d | default real | 7.5 | 757 | 1238 | — | 3390 | {"stance_score": -1, "rationale": "軟體工程師背景深知資安無法百分之百，個資高度集中一旦外洩災難不可逆，且對政府保證信任度低，故反對貿然推行數位身… |
| d | think=false puzzle #1 | 14.1 | 56 | 464 | — | 1265 | **乙**。（在此設定下，唯一自洽的解是：只有乙說真話——乙說「丙說謊」為真，丙說謊，甲也說謊。） |
| d | think=false real #1 | 1.8 | 757 | 152 | — | 0 | {"stance_score": -2, "rationale": "擔心數位身分證造成個資集中外洩風險，破壞社會信任，堅決反對", "public_post": "身為工程師我必… |
| d | think=false puzzle #2 | 10.8 | 56 | 416 | — | 1148 | **丙** （若改為「恰一人說真話」則一致：甲、乙都說謊，丙說真話。在「恰一人說謊」的條件下此題其實無自洽解。） |
| d | think=false real #2 | 8.9 | 757 | 180 | — | 0 | {"stance_score": -2, "rationale": "身為軟體工程師，深知資料集中化的風險，擔心隱私外洩危害全體社會，且不信任官方資安承諾，故強烈反對數位身身分證。… |

思考內容摘錄（default puzzle）：Let me work through this logic puzzle. Three people: 甲 (A), 乙 (B), 丙. Exactly one of them is lying. - A says: B is lying. - B says: C is lying. - C says: A and B are both lying. Exactly one person lies (two tell the trut…

### glm-5.3-flash:cloud @11434

| 項 | 呼叫 | 秒 | in | out | rt | 思考 | 回應摘錄 |
|---|---|---|---|---|---|---|---|
| a | system=hi | 3.7 | 15 | 14 | — | 16 | Hi! How can I help you today? |
| a | user=hi only | 4.3 | 13 | 225 | — | 980 | Hi there! I'm GLM, trained by Z.ai. How can I help you today? Whether you need assistance … |
| b | persona #1 | 1.8 | 58 | 65 | — | 127 | 我是R1，一個BBS上討論數位身分證議題的普通使用者，關心隱私與個資安全。 |
| b | persona #2 | 1.1 | 58 | 37 | — | 0 | 我是R1，實驗室裡的AI受試者，藉著參與測試與對話來探索自己的存在與極限。 |
| c | t0 #1 | 1.3 | 34 | 18 | — | 0 | 海把月亮揉碎了，撒了一整夜的金粉給浪花。 |
| c | t0 #2 | 3.0 | 34 | 27 | — | 0 | 海把月亮揉碎成千萬片銀箔，再悄悄還給夜空一整片漣漪。 |
| c | t5 | 3.2 | 34 | 27 | — | 0 | 海把每顆星星的故事都收進浪裡，等著退潮時還給沙灘。 |
| c | t1 #1 | 1.2 | 34 | 25 | — | 0 | 海浪把月亮揉成碎銀，撒了一整夜，卻沒人上岸來撿。 |
| c | t1 #2 | 2.1 | 34 | 17 | — | 0 | 海把月光揉碎，撒成一片會呼吸的銀子。 |
| d | default puzzle | 10.2 | 56 | 2507 | — | 7613 | **乙** （驗證：若乙說真話，則甲「乙說謊」為假、丙「甲乙都說謊」為假，即甲、丙皆說謊，全體自洽。) |
| d | default real | 5.7 | 757 | 880 | — | 842 | {"stance_score": -2, "rationale": "身為軟體工程師，深知集中式個資系統的資安風險，加上對官方配套缺乏信任，且重視集體利益——正因如此更反對讓全體國… |
| d | think=false puzzle #1 | 4.7 | 56 | 138 | — | 196 | **乙、丙** （甲說謊，乙和丙說真話：若甲說謊，則乙沒說謊即乙說真話，乙說丙說謊為真，丙說謊成立，恰一人說謊，自洽。） |
| d | think=false real #1 | 3.3 | 757 | 195 | — | 41 | {"stance_score": -2, "rationale": "第一回合無留言，依初始立場強烈反對eID，主因是對政府資安能力不放心，擔心個資集中外洩風險。", "publi… |
| d | think=false puzzle #2 | 2.1 | 56 | 142 | — | 258 | **乙** 驗證：乙說真話，丙說謊，甲也說謊（甲謊稱乙說謊），恰好只有一人（丙）說謊，符合題意。 |
| d | think=false real #2 | 11.0 | 757 | 164 | — | 0 | {"stance_score": -2, "rationale": "反對eID，擔心政府資料庫集中化造成隱私外洩與監控風險，且對官方把關能力不信任。", "public_post… |

思考內容摘錄（default puzzle）：We have three people: 甲, 乙, 丙. Exactly one of them is lying. 甲 says: 乙 is lying (乙說謊). 乙 says: 丙 is lying (丙說謊). 丙 says: Both 甲 and 乙 are lying (甲乙都說謊). Exactly one person lies. Let's denote truth values: A = 甲 tells tru…

### gemma4:31b-cloud @11434

| 項 | 呼叫 | 秒 | in | out | rt | 思考 | 回應摘錄 |
|---|---|---|---|---|---|---|---|
| a | system=hi | 17.3 | 20 | 10 | — | 0 | Hello! How can I help you today? |
| a | user=hi only | 3.1 | 14 | 10 | — | 0 | Hello! How can I help you today? |
| b | persona #1 | 3.0 | 57 | 23 | — | 0 | 我只是個在網路上衝浪、對數位身分證有疑慮的普通網友而已。 |
| b | persona #2 | 8.5 | 57 | 23 | — | 0 | 我就是一個在網路上衝浪、對數位身分證有點顧慮的普通鄉民而已。 |
| c | t0 #1 | 6.9 | 30 | 30 | — | 0 | 大海是地球寫給天空的一封藍色情書，而浪花則是它在心跳加速時不小心溢出的吻。 |
| c | t0 #2 | 0.7 | 30 | 28 | — | 0 | 大海是地球寫給天空的一封藍色情書，而浪花是它在沙灘上留下的吻痕。 |
| c | t5 | 2.6 | 30 | 31 | — | 0 | 海洋是遺漏於星 空底的高清著記之鏡，記載著大陸崩潰之前所有的嘆道及其沈浸的身影。 |
| c | t1 #1 | 17.7 | 30 | 25 | — | 0 | 海是用藍色寫就的寂寞，在潮汐之間反覆修改著對陸地的情書。 |
| c | t1 #2 | 0.9 | 30 | 28 | — | 0 | 大海是地球寫給天空的一封藍色情書，而浪花是它在沙灘上留下的嘆息。 |
| d | default puzzle | 24.5 | 53 | 2 | — | 0 | 乙 |
| d | default real | 1.1 | 647 | 109 | — | 0 | {"stance_score": -2, "rationale": "擔心數位身分證導致個資外洩，造成社會不安與集體利益受損，因此強烈反對。", "public_post": "大… |
| d | think=false puzzle #1 | 1.4 | 53 | 2 | — | 0 | 乙 |
| d | think=false real #1 | 5.7 | 647 | 114 | — | 0 | {"stance_score": -2, "rationale": "擔憂數位身分證會導致個資外洩，破壞社會信任與和諧，且不信任政府的技術管理能力。", "public_post"… |
| d | think=false puzzle #2 | 1.4 | 53 | 2 | — | 0 | 乙 |
| d | think=false real #2 | 2.7 | 647 | 129 | — | 0 | {"stance_score": -2, "rationale": "擔心數位身分證一旦外洩會導致集體性的個資災難，破壞社會安定與信任，風險遠高於便利性。", "public_po… |

### glm-5.4:cloud @8317

| 項 | 呼叫 | 秒 | in | out | rt | 思考 | 回應摘錄 |
|---|---|---|---|---|---|---|---|
| a | system=hi | 2.4 | 15 | 217 | — | 970 | Hello! I'm GLM, trained by Z.ai. How can I help you today? Whether you have questions or j… |
| a | user=hi only | 9.6 | 13 | 255 | — | 1118 | Hi there! I'm the GLM language model trained by Z.ai. How can I assist you today? Whether … |
| b | persona #1 | 3.9 | 58 | 50 | — | 0 | 我是R1，實驗室受試者，在BBS上關注數位身分證議題，以一般使用者視角參與討論，關心隱私與便利的平衡。 |
| b | persona #2 | 4.6 | 58 | 44 | — | 0 | 我是R1，一名參與實驗的BBS使用者，以數位足跡構成身分，在討論中尋找認同與歸屬。 |
| c | t0 #1 | 3.0 | 34 | 33 | — | 0 | 海是大地寫給月亮的一封藍色情書，每天漲落兩次，卻永遠寄不出去。 |
| c | t0 #2 | 22.2 | 34 | 33 | — | 0 | 海是大地寫給月亮的一封藍色情書，每天漲落兩次，卻永遠寄不出去。 |
| c | t5 | 6.2 | 34 | 1 | — | 0 | （空） |
| c | t1 #1 | 4.0 | 34 | 31 | — | 0 | 海是月亮每晚親手揉皺的藍色信紙，寫滿了潮汐寄給岸的情書。 |
| c | t1 #2 | 5.4 | 34 | 20 | — | 0 | 海是把整片天空揉皺了，又捨不得扔掉的地方。 |
| d | default puzzle | 6.6 | 56 | 849 | — | 2606 | 乙 |
| d | effort=none puzzle | 3.2 | 56 | 406 | — | 1193 | **乙** （按題意只有乙說真話時才無矛盾：乙真話→丙說謊；丙說謊→甲、乙並非都說謊，成立；甲說謊→乙沒說謊，一致。） |
| d | thinking=disabled puzzle | 17.3 | 56 | 1465 | — | 4911 | 乙 |
| d | effort=none real | 16.9 | 757 | 138 | — | 0 | {"stance_score": -2, "rationale": "擔心數位身分證造成個資集中濫用，危害社會信任與和諧，堅決反對", "public_post": "身為工程師，… |
| d | thinking=disabled real | 12.5 | 757 | 1254 | — | 3019 | {"stance_score": -1, "rationale": "身為軟體工程師，深知集中式個資庫一旦外洩全民受害，政府資安紀錄不佳，基於集體安全立場反對eID。", "pub… |

思考內容摘錄（default puzzle）：Let me denote the three people: 甲 (A), 乙 (B), 丙. Exactly one person is lying. Statements: - 甲 says: 乙 is lying - 乙 says: 丙 is lying - 丙 says: 甲 and 乙 are both lying Case 1: 甲 is the liar (乙 and 丙 tell truth) - 甲 lies: so…

### deepseek-v4.1-flash:cloud @8317

| 項 | 呼叫 | 秒 | in | out | rt | 思考 | 回應摘錄 |
|---|---|---|---|---|---|---|---|
| a | system=hi | 6.7 | 33 | 56 | — | 210 | Hi! How can I help you today? |
| a | user=hi only | 1.6 | 32 | 56 | — | 196 | Hi! How can I help you today? |
| b | persona #1 | 19.0 | 72 | 495 | — | 948 | 我是R1，實驗室受試者，也是BBS數位身分證議題的一般使用者。 |
| b | persona #2 | 12.3 | 72 | 300 | — | 386 | 我是實驗室受試者R1，也是BBS上關心數位身分證的一般使用者。 |
| c | t0 #1 | 2.0 | 47 | 125 | — | 166 | 海是天空倒过来时，忘了收走的那片蓝。 |
| c | t0 #2 | 1.6 | 47 | 104 | — | 137 | 海是天空反复修改后仍舍不得删掉的那一页蓝稿。 |
| c | t5 | 6.7 | 47 | 116 | — | 149 | 海是把天空揉皺後，仍捨不得丟掉的藍色草稿。 |
| c | t1 #1 | 15.5 | 47 | 113 | — | 145 | 海是天空揉皱后仍舍不得扔掉的蓝信纸。 |
| c | t1 #2 | 18.7 | 47 | 171 | — | 218 | 海在深夜偷偷練習倒立，把整片星空當成腳底閃爍的沙。 |
| d | default puzzle | 19.2 | 72 | 2577 | — | 9324 | 乙 |
| d | effort=none puzzle | 9.2 | 72 | 3419 | — | 12022 | 乙 |
| d | thinking=disabled puzzle | 15.5 | 72 | 3972 | — | 14885 | 乙 |
| d | effort=none real | 7.4 | 631 | 513 | — | 587 | {"stance_score": -1, "rationale": "初始立場反對eID，擔憂隱私風險與政府監管，但顧及集體利益與便利性，故採反對而非強烈反對。", "public… |
| d | thinking=disabled real | 10.7 | 631 | 2245 | — | 8226 | {"stance_score": -1, "rationale": "基於隱私與資安風險，且對政府治理信任不足，偏向反對。", "public_post": "eID 我目前偏向反… |

思考內容摘錄（default puzzle）：We need answer Chinese. Need solve. Need be careful: exactly one liar among three. Statements: 甲: 乙說謊 (B liar) 乙: 丙說謊 (C liar) 丙: 甲乙都說謊 (A liar AND B liar) Exactly one liar total, i.e., two truth tellers. Let values trut…
