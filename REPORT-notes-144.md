# REPORT-notes-144 - the draft of 1.4.4's release notes

The plan: from `git log 35bcc553f1..HEAD`, write CHANGELOG.md's section "### Saguaro 1.4.4 (draft)" over 1.4.3-rc2's,
in the style of the 1.4.2 and 1.4.3 sections - only what a user notices, short, plain words, no internal names, no
numbers without a source in the commit or a report, a thing behind a switch that is off named with its switch as off,
the contributors' work (PRs #59, #60, #61) with their GitHub names as the commits have them, no mention of Maya - and
this report: commit | in the notes or why not.

## What changed

- CHANGELOG.md: the new "### Saguaro 1.4.4 (draft)" section (72 lines), inserted above the "### Saguaro 1.4.3-rc1
  (prerelease)" section, which is kept below it. Commit 4f4e53d44b.
- REPORT-notes-144.md: this file. No other file touched.

## How the plan was read (decisions, with reasons)

1. **"over 1.4.3-rc2's"** - this branch's CHANGELOG has no 1.4.3-rc2 section. The v1.4.3-rc2 tag (35bcc553f1) sits on
   a sibling lineage that diverged from this one at 3254f1b633; its section ("Fixed on the model host since
   1.4.3-rc1") exists only there. The top section here is "### Saguaro 1.4.3-rc1 (prerelease)". The draft was placed
   above it and the rc1 section kept: the changelog's own convention keeps every release's section (the 1.4.1 section
   points at "the prerelease sections below"), and 1.4.3-rc1 is a tagged release. Replacing it would have dropped a
   published release's notes from the file. If the manager wants the draft to stand in place of the rc1 section, or
   wants the rc2 tag's "fixed since rc1" bullets merged in here as well, that is a one-section move; the rc2 bullets'
   content is already covered by the draft (see 3 below).
2. **The range's scope** - `35bcc553f1..HEAD` is 1043 commits: 980 up to and including d28390cc11 and 63 newer. The
   980 are the 1.4.3-rc1 work; the CHANGELOG commits inside the range (16fa2a9eac .. d28390cc11, listed in the
   appendix) already wrote the 1.4.3-rc1 section from them, so the draft does not re-note them. The draft covers the
   63 newer commits (d28390cc11..HEAD), the work no section records yet. The 4 commits between the v1.4.2 tag and
   the divergence (d2cf38cf86, 60d33d8103, cc5ae616c8, 3254f1b633) are ancestors of the rc2 tag and not in the range.
3. **The rc2 tag's bullets vs the 63** - the rc2 tag's section lists four fixes ("three or more chats ... waited for
   ever", "a restart could bring back the chat as it was before that", "two chats with the same beginning ... one of
   them was gone", "cut at 0.95 ... min_p above 1 ... penalty_last_n above 4,096"). Those are exactly commits inside
   the 63 (9b79462407+6170ae0eda, 42cc911e86+adec29cda2, 58e600d87f, a657dbd142+ea8cffa519+532c1ae448+0ecdda747a),
   so the draft covers the rc2 content without importing the sibling lineage's text.
4. **PRs #59, #60, #61** - mapped to Bg983HjPD992's three sm_61 commits: #59 = 6af0caa753 (sm61_hc_fp32_rows;
   1698f78084 names "PR59's seam"), #60 = 53db26c6f6 (sm61_batch_gdn; the pr59-61-join-144 merge body names "PR60's
   recurrence tracker (BatchPath / note_path)"), #61 = a6f0840dcd (sm61_batch_attn; "PR61's attention tracker
   (BatchAttnPath)"). The commits carry no PR numbers of their own; the mapping is from the merge notes above. The
   credit is "thanks to Bg983HjPD992", the name the commits carry, in the rc1 section's style.
5. **Fault recovery is Glimmer's** - 223f11e920 recovers only "where the memory seat and the family say they can take
   work again", and Glimmer is the only family that says it (Model::after_fault, models/glimmer/glm_model.cpp:2951;
   the default is false). The draft says "The other families still end the session, as before."
6. **Numbers** - every figure in the draft has its source in a commit or in docs/SETTINGS.md, checked one by one
   (0.95 / min_p 1 / 4,096 / 64: a657dbd142, ea8cffa519, 532c1ae448, 0ecdda747a; 20 s / 10 s: a6aa30d3fd;
   0.4-0.7 GB: 58e48fe123; 2 to 8 slots: 53db26c6f6, a6f0840dcd; 8192 rows / 256 MiB: 6af0caa753; 16,384 tokens:
   8857f8c275's diff; 4.6 s / 3.1 s / 2.5 s: 65cdae7c1e; "compute capability 6.x", "only the Tesla P40 is measured",
   gdn_p40 / attn_p40 / scores_p40 / int8 K/V: the commits' docs/SETTINGS.md rows). The sm_61 trio carries no speed
   figure because none of the three commits gives one ("Only the P40 is measured").

## Commit | in the notes or why not

The 63 new commits (d28390cc11..HEAD), newest first. "Yes" gives the draft's bullet; "No" the reason.

| commit | in the notes, or why not |
|---|---|
| d09c93f811 | No - test infra: the stress suite's seed set missed the collision's seeds; a planted fault shows the module catches it. |
| adec29cda2 | Yes - "After you went back to an earlier message in a chat, or stopped before the next save, a restart could bring back the chat as it was before that" (with 42cc911e86). |
| f2d9e02d23 | No - test: pins what adec29cda2's fix leaves on disk. |
| e9f3e4b950 | No - test infra: the toy cancel test's length assert passed with the cancel broken; the finish now says the cancel ended it. |
| 0ecdda747a | Yes - sampling bullet: a penalty_last_n of -1 (the whole context) counts over the whole context, not the last 64 tokens. |
| c3cd324b14 | No - test: fault-injection meta-tests over the stress harness. |
| 81554eae14 | No - test: the seeded stress of the driver under disorder. |
| 493581c251 | No - test: pins the window-slide edge apart from the seeds (the fix is 64b259f2c2). |
| 151553452d | No - test infra: the update test modules skip with a reason in a Python without the server's deps. |
| 64b259f2c2 | Yes - saved-chats bullet: a chat whose KV window is smaller than two K/V pages no longer hangs when its window slides. |
| f1796b6bd6 | Yes - "Cancelling --update now leaves the install as it was: every config the run already updated goes back". |
| 1d85164dc4 | Yes - saved-chats bullet: a chat that pauses for memory is settled before it is saved to RAM. |
| b9311b68b4 | No - docs only: five Qwen rows of docs/SETTINGS.md now say what the model host reads too; no behaviour change. |
| df1e563f64 | No - test: a windowed chat's edited turn reuses its restore point (pins 8857f8c275). |
| 8857f8c275 | Yes - switch bullet: SAGUARO_HOST_POINTS, off until measured (named with its switch, as off). |
| 58e48fe123 | Yes - picture-readers bullet: the CPU reader no longer initialises the GPU backends (0.4-0.7 GB); --gpu with no device is one plain line. |
| 0061626111 | Yes - picture-readers bullet: one plain line instead of the loader's ERROR lines. |
| 45abba1668 | No - a log line behind SAGUARO_DEBUG (verbosity); not what a user notices. |
| 4b5ad1892c | No - test: Glimmer's read-beside test with a picture beside the answer. |
| 4f1f64ae50 | Yes - "The start banner names the engine that runs". |
| 4c57863949 | No - a detail of the SAGUARO_HOST_READ_JOIN switch (the load line names the setting Qwen needs with it); the switch bullet names the switch, as the plan asks. |
| f24bb2cc64 | No - test + report: the read-join cancel-either test and the report's design/counts. |
| 658c687be5 | No - test: the toy family's tests for the join. |
| 2aa15d626f | Yes - switch bullet: SAGUARO_HOST_READ_JOIN, off until measured. |
| 41734f86ca | No - test: the store stress's toy model and twins saved in one go. |
| 58e600d87f | Yes - saved-chats bullet: two chats with the same beginning no longer save over one file's name. |
| 42cc911e86 | Yes - saved-chats bullet: the edit a restart used to bring back (with adec29cda2). |
| 0ff6aeae66 | No - test: the seeded random stress of the conversation store. |
| b4c67aedb3 | No - test: the host stress under steps and reads; it finds the hang. |
| fb0213ac6d | No - test: a refusal that never ends must still end every request. |
| 871be5a79d | No - test: the host stress refuses reads and steps at the model level. |
| 4b8be25e6b | No - test: the seeded stress of the host loop. |
| 135c5b5a7d | Yes - load-lines paragraph: prefill_mmq_skip, sm61_dense_mmq, sm61_dense_mmq_skip and --vram-elastic say at the load what they took or why. |
| 654152aebf | Yes - load-lines paragraph: sm61_batch_gdn and sm61_batch_attn say at the load what they took or why. |
| 532c1ae448 | Yes - sampling bullet: a penalty_last_n outside 0 to 4,096 is limited to those values. |
| ea8cffa519 | Yes - sampling bullet: a min_p above 1 is limited to 1. |
| a657dbd142 | Yes - sampling bullet: a request that names no top_p is no longer cut at 0.95. |
| 7b114c2834 | No - build tooling: the kernel_symbol_dup check errors on objects it cannot read. |
| 448b9dc654 | Yes - Glimmer fault bullet: a fault before a chat's first token re-reads the chat from the start. |
| 65cdae7c1e | Yes - switch bullet: SAGUARO_READ_STOP_LAYER, off until measured; the 4.6 s / 3.1 s / 2.5 s figures. |
| e981f63e0b | Yes - "A video sent to a model without its picture file is told that, not that pictures work". |
| a1dec95f31 | No - test: faults and refusals for card memory in the same reads and steps. |
| 6c77ad613d | Yes - folded into the hang bullet ("tries the rest again"; the retry timing and the cancelled part's end are the bullet's detail). |
| 9b79462407 | Yes - the hang bullet's headline: three or more chats refused memory no longer wait for each other for ever. |
| 6170ae0eda | Yes - the hang bullet: a read refused for card memory parks one idle chat to make room. |
| 64ae78556e | No - .gitignore: models/glimmer is source. |
| f2abd58ff7 | Yes - "The Models page's switch line names the model loaded before and the one it switches to". |
| 3ee0dd97e1 | Yes - "A HIP build takes --gpus 0 as --gpu 0 does". |
| 53db78e1fd | No - test: the exit save's tests. |
| a6aa30d3fd | Yes - saved-chats bullet: the stop's save follows the disk's own pace (20 s / 10 s) and its last line names the chats. |
| a18cba6688 | No - test: the three joined settings off means today's kernels, buffers and graphs. |
| a6f0840dcd | Yes - sm61_batch_attn bullet (#61, thanks to Bg983HjPD992, off by default). |
| 1698f78084 | Yes - sm61_hc_fp32_rows bullet: "The model host takes it too, after the prompt paths are up". |
| 53db26c6f6 | Yes - sm61_batch_gdn bullet (#60, thanks to Bg983HjPD992, off by default). |
| 6af0caa753 | Yes - sm61_hc_fp32_rows bullet (#59, thanks to Bg983HjPD992, off by default). |
| 154162a2b0 | Yes - "A card that fails while a chat gets its memory now ends the session, on CUDA and HIP too". |
| 0dc8a3e8fa | Yes - Mac bullet: a command buffer macOS ended no longer ends the session. |
| 223f11e920 | Yes - the Glimmer fault bullet's headline: the chats go on from their last kept state. |
| a6e257d853 | Yes - Mac bullet: a drafter that failed stays off until the next load, said once. |
| 74ad7797b4 | Yes - Mac bullet: a device error fails the step instead of ending the program. |
| 03bfbd1345 | Yes - Mac bullet: the runtime takes work again after a command buffer macOS ended. |
| b67bac8bea | Yes - "A refused picture file now reaches the page like every refusal, and a host that ends before its hello says why there". |
| 7a8929f176 | Yes - "on a Mac the model host refuses a picture file in plain words". |

The 980 older commits of the range are bucketed with their hashes in the appendix below: merges (no content of their
own), job records (REPORT/REVIEW - never in a changelog), and the 1.4.3-rc1 work itself, whose user-visible items are
in the "### Saguaro 1.4.3-rc1" section below the draft - that section was written from exactly these commits by the
CHANGELOG commits inside the range, so the draft does not re-note them.

## Tests run and their results

None. The plan names no test module, and the change is text only (CHANGELOG.md): no code, no test, no docs other
than the changelog itself, so there is nothing to run. The plan's rule "run ONLY the test modules the plan names,
one at a time" is satisfied by running none.

## HIP / CUDA

No HIP or CUDA check: the change touches no source file, so there is no changed file with a HIP part and no target
the change touches. Nothing was compiled; no card run is owed from this job.

## Open questions

1. Placement: the plan says "over 1.4.3-rc2's" but this branch has no rc2 section (the tag is on a sibling lineage).
   The draft stands above the kept 1.4.3-rc1 section (decisions 1 and 3). If the manager wants the rc1 section
   replaced, or the rc2 tag's bullets merged here, say so; it is a one-section move.
2. The PR-number mapping for #59/#60/#61 is from the merge notes, not from the commits (decision 4). If GitHub's
   numbers differ for Bg983HjPD992's three sm_61 PRs, the credit line needs the right numbers.
3. The 980 older commits were not re-audited against the 1.4.3-rc1 section beyond the themes above; that section was
   written from them by the notes commits inside the range. A gap audit of the rc1 section, if wanted, is its own job.
4. 45abba1668 (the window's give line behind SAGUARO_DEBUG) and 4c57863949 (the read-join load line's detail) were
   left out as log-only; if the manager wants load-line changes noted, they are one line each.## Appendix - the range's 980 older commits (35bcc553f1..d28390cc11), by bucket

Every hash below is in the plan's range 35bcc553f1..HEAD but not in the 63 newest commits (d28390cc11..HEAD), which the draft above covers. The 980 are the 1.4.3-rc1 work; the CHANGELOG commits inside the range - 16fa2a9eac, 4d72c7948f, 4b4e346eeb, 51e5d7b930, a8376909df, 4953d5a159, 9836a03dcb, d3281134bc, cb980fa748, dda207fb96, 6ee14c690b, 5f7ce77aac, cd35673f1a, 8c7b3dbd74, 3569e6b804, af33ec9573, 6593e8e62a, 049efe0617, 715b0c8aa3, 519418cdba, d28390cc11 - wrote the "### Saguaro 1.4.3-rc1 (prerelease)" section from them (and the 1.4.2 section from the early ones). The draft does not re-note them; that section is their record.

### Bucket 1 - merges (170): no content of their own; the merged work is in buckets 2 and 3.

8c891ada42
5f9e6a4b0e
9f00e1153c
aeb5fbd518
72a1bd39bc
5b8bdbbbb8
043ba402ca
33e7d9469a
adf875bcda
470f3053a0
e2124f0bf3
6b0456475c
c788841949
4a298b5ff8
923f0ceade
636a1b89bc
3838be174f
54e29e77c7
f08e80e4fa
cb9aeb0f9d
acfaea9047
a507f2c2b6
a917507f21
4ed621612a
c2137f0ac9
4be1763fc9
fe1fc45171
2481828127
52fd149d19
95943ba27e
2380cb7056
3f76ec0404
fbfefb3430
ea42520805
17dad28eef
38590d8e51
6efffd4a75
99461a3d2c
8f33c5185d
5615068496
e904fb67ad
84145ca588
96655b590b
b5f6c298cb
cf659a096f
68e5d8edf6
1ec1489f26
9f93fae560
050cf5ab21
f56ea13183
271479e182
c81f5a6464
a475d36e60
d3f8340f70
41ddb39e33
ae2497f4a4
548981779b
35f460c4aa
d096d05cd7
9327f7e6a0
69e5e4e596
20193769ce
0ccaf6eef9
4ec7f5a3e4
7a6f0b4506
908e1e419e
8e2d57c3ff
e54fc4b0a4
2a567220e2
acfa051357
97dcafb86d
5af810e2ba
7621b10316
a15a396839
953e5cde30
495bf18bf9
1a19d88023
88351af701
97fe8c9f8b
9ae2263994
a073dc3ba0
a303e45a84
ab178d2e25
0c6016b57b
ba2f744685
3c80911ade
192c4a08c4
f7d0392e95
4ca81af0f3
9a4ebfb226
efe6150b0d
bb4865e46a
81040b142d
f63c8fd36d
62103837d3
ded19dcfb3
bd3f750fe0
11c2b8cd87
cce622efc9
ca2d6e3059
80a269516d
bd6a82bbea
597c9d3590
beffc23246
b7c7960014
3c404befa8
d25e7456d9
5854066521
6f8efed054
a3b6c78cb7
919136f1ee
9391701b27
0e763fc9f7
60ba87e2ab
0677a3238d
b92555f322
d88355069f
6770d916db
b19d66ff52
1f990f34fb
65840d840f
44e56a9e28
7c91e1e159
7417baf138
fdde06ac77
692a566f07
db35281a43
0ab6a9e7ca
84ee817fd0
9e788e5259
7b8c7e3c7d
fc09d754bf
85ce529be6
f4f245c425
1de308de5e
0431da1d20
bc501087a0
666b08a711
0edaf86fd1
340fe5e493
23ff49897f
13ec6791e4
bf2f4f4928
3794662a95
43213771e6
021468e566
5a6ebd59d5
60c7b8260e
27ea9b21fa
79cfb2d1ce
0847f205c5
d4634e558a
d2d2066f8b
9c3cfab6e2
f7c934aca5
948298cc70
6086eb63c4
62e4b04c6a
adb9e2fdf4
88a9c00bae
627f3d7b8c
7d83c3c912
866f4a8b1a
05387168d4
29d1d15e7a
6a805df914
262f7a23fd
94472c8986
ad60ccc764
9c72b1f982

### Bucket 2 - job records (233): REPORT/REVIEW/review/report commits - not user-visible, never in any changelog section.

73f72cab0a
f942b8f346
134565dbde
342e866f42
d65472f65a
a4afca10b6
05109d7a67
4c273ce3b2
4adb9d2e3b
ea2049435f
bdb2691984
e811b26f35
f603c31ec0
b16bef34dc
c39191d923
bbbbe46923
ae74ff1361
18d2105921
61bdc6a258
a1135c8ee5
ffd0eec7bc
c44fdf4c85
378cf60b15
117ac77b94
9dce37ac9d
fefe39fc15
d1fd475680
93e4a3bb1d
18c2b186c7
8e6e6e8721
17ce699af6
07fe78d92d
aae1760120
35a851dd3f
d990f82ded
a66d38caca
51aa70fb29
6dceaf05f8
f9e1059f03
9187d6aea2
b9d83e2851
c6d678325d
86cca3aca7
475149530b
f1e8966ed7
0a1cfc2318
addb35078f
4949920e76
b7fcb3dace
f756f6ab09
fd48d6ccbe
cb7477162d
1e3e2369f1
9313b2728d
4f7dd41213
05cd98be79
cf53b48e16
a410f49699
49a8375b0b
fee314be94
10929cfec1
cffda11047
c4935e27c4
4dc2d787e7
a580e036d0
65708785e7
1ba7093560
260d7c0046
2943c66881
f8fb9795f0
028ea61ba3
1f76dca832
3f9fbc2d7c
bdfe2566f7
74022c10a6
776514404f
70f77a663b
9b13038b52
afd4585d37
da9ed6e4d6
d4bdf7d066
5c01fdd70a
a31ca9c8c4
b5461c6fca
ede653167a
3fdd1f2368
4a0b596719
8a4b163a5e
c886f55178
8a24fb1c82
6193917854
14115f1292
7adf481144
b5f63e704c
bcb5e7d31f
6bcc74ab6e
f7afacb909
b0ab59ce62
61754cae38
4d0f982e0c
291a426332
9ca69a883b
c1e223116a
eaf10bbee8
25a22a54ea
a5984bb17a
1ed1c6b07a
1fee04a76a
3e260e70bd
50f284a4c8
8b3dc7f634
8c94c86a15
ceea472bba
c06e6e330a
0ff926d807
c99ef0c46f
8acd9f77a3
6eb128b540
b043e043f9
9f29de6a99
3f2ab934f7
85e3533fdb
75274c5129
e43105a84a
5f1946c715
f304105be1
2bc67b64ed
18ceab5068
12c6a95698
04dbd3c986
f4c8600171
e839a17593
2dfa80a02f
bfa6c38db8
b31aff0928
f0959635ef
a294a6037c
3cf8159a3e
d737571641
a52814f43f
5bb4f1505c
581ab902f9
b92bf1ac11
93367efb0d
5866e75724
201e12e385
fbb4eda2c0
638050f2c4
b545e956bf
2acef0c982
5549cb70a5
3c8550f97e
b420e1e66a
4e8c7f556c
5ce621f6a9
817a4c956c
25d03c6f8f
c8c6959fe2
da1ce87b5f
5945bd2ccf
942655631c
57cb27129f
8a1a3f94ee
3658676d66
edea2c1343
22861bd729
19a601fd9f
a25e7b9a01
17464d8fbd
e28f6f83a2
4700f3ef40
c3edc3eacf
bc458a7ff5
f097ed207b
bf7e93c059
48e1593e41
94c63ec2ee
1fd29232c6
f4fecda714
ae312141ff
1f78c578f3
f481ee3b8b
9f2092becb
a9e14a8753
3dc60b9dc1
bb2fa8ce81
0afc1ee2e6
113651b360
7b54d16c06
bbb42fe65d
ff4cc90305
0c11c86aec
5898dde9f2
f5d8bd7b92
07472082fe
975f0710ea
6673babe12
f96547b63b
53e65e12f4
88786042b3
4098f97c71
34a7fe6b9a
24fa5b0936
7ec4e466c6
9ffa63f94b
1a149ba519
daa7c42e41
de1a9e711c
940bc63cd2
25287e84c3
ffcc441428
54101618ae
b4fe9d342f
913796c00d
52cda1b0df
3f51e2460f
150d0ac85b
0c92e3237a
9bd945719f
d97abe916c
6af7d28368
f6cc87d78d
cc74203ba4
0ae3b507f9
e9d2cc4d81
4ed6dc34e6
f32ab61b49
2e3d332b99
6a6e7f1feb
8412601551
15f31a6d7e
2a38f8e744
2931056797

### Bucket 3 - the 1.4.3-rc1 work itself (577, including the notes commits listed above): the user-visible items among these are in the "### Saguaro 1.4.3-rc1" section below the draft (the Qwen-on-model-host port and its saved chats, pictures and video, the contributor PRs #45-#56 with StrikeDeader and Bg983HjPD992, the sm61_pattn_scores setting #53, the setup/start/update fixes, the saguaro-qfn hang fix); internal steps, unbuildable intermediate ports and test commits are what a changelog leaves out. The draft does not re-note them.

0498d0263f
0cd226003b
6f85f79620
69322d9c2a
4844f1ff2c
51acf53f89
d8b36ff377
c1a6726c62
9685f61e3b
0ffa2b2c40
7ada7cf12f
425e699542
8e8ec2094a
53f531e082
8037c46908
437494b81a
e4cec3acab
47af70856b
10f5843da1
3d45a842e7
a76943bf25
9cac3112cc
9e09aa3308
c37bb0fa2e
9134af73d6
60ca2653ba
91c2b08609
88a125cfd9
eb484a221a
9111c287e5
5d77a32de3
319708f04e
f5bd22a2b2
4d64f64eeb
df85651fe6
c606957ef1
4a075408d9
4a0d7fd30a
e4071e2a7b
20c39cdaa1
52b93fc4e3
f59be41806
468477576c
2ad98fe32d
c21e049463
6da560191b
d40abaeb77
5445ced73a
87db31bdbc
cdb186eb70
2908230eb1
983a8b4bea
88882b25d7
ee1b08b8c8
0f452e7e98
f98e555e0f
71efa237ed
0352687375
f253ed991f
af79901b95
d62d2fd8ae
c4a8099997
38acb51a51
73f1148575
479f51977e
d960d23ec0
2515c447a0
b6591ec751
cd063ad48a
13d3d92ab2
ddd49dacba
c30a2a250d
25e9bd3eff
e0de00da30
cb5423e57e
9da482f1d0
8f9c4fbdeb
9b0c1a80e1
35085190ee
0ccfaf663a
c664a49265
f09bc1906f
df5c3b7acf
9709540ae3
c46bfeb00b
840ca8ffb7
c709af6514
e7dbf4ee4c
8910030bd8
c6bc77a4d4
826d641ab4
0d53668f85
72918fd9d4
82d36461c2
eb09709b53
4fcf8b2abb
58f6327030
b5b178b06d
1b734e792d
909cc5a967
0201ddc526
904d7be56b
91fd651a5a
9bc97df8ff
26c0b9a50d
19c33a8c21
73e5aa723d
fcf91d888b
38d602ebda
2edacf125f
825b925dec
7705c03378
a6a7dae8e8
01247b2917
046ef8b95c
8105211d01
f83ccc213a
9ca7088b47
2c37f00b2d
f2a1e5c764
5b06db11f4
2472d23c1a
d3c5833597
25e3dad9d0
6051b6ccde
7598a95cb1
82271299c7
92e05e2916
e02f8366dc
9f57f7e72d
9497c86124
abd81484bc
367c65b7ed
d61ba1f6ed
c7e4fb65c4
6374e9bbc9
aa851576cf
b201fab5c4
9ad7d82783
7b58acd9fc
00f31b126d
55a9032aea
d1499ffec5
e02a93cf7e
a50859aa4b
1ec4a68cb5
94679224ce
428521b477
e750919d69
91941563ac
2ce5d5d30c
68bfe541e0
c7d37ab965
98019de280
4f47b3a246
b5f5dfa20a
9711bb39d9
418ccb0610
e6b087fdee
bd6641bc92
192874ebea
e2b461ece3
ddb2b07849
bb3b14361c
b1022da5c7
f2196c4442
e489e43ddc
65e595d252
8f31b8ec41
50f6368160
9a672370dc
8af373ac7e
8eb69477c3
a9fb0ec2ee
b468ccf85a
fd5a529efa
91c23c6716
cb8d8cdcdc
59cd66411c
63201688d9
d36925ac25
c9616567cc
a66a7aad00
12b4c9127a
941261e7d9
fa7af008b4
7706bb3c7c
b9b236df2b
97e986cdc6
c3d9c03f1d
d5c4a235a6
41fd36db48
2abf110c1c
b8665a328f
98e067a87d
57fcfb8e01
9f1d30ba19
c7e3abfc57
ebb08ce1ff
965a9623cd
bcfbeba5a5
ec0b0188ca
278cc798bd
a364018a92
40b280829f
4969a1aa33
3f06fc3753
d9bda98883
2d9a856020
4935e892ec
d1436e5f6f
014379c2bf
b8f58f53cf
b30894554d
760b7ba54a
cc77a3a3c2
3d349fd0ee
d8d9025abe
02be544883
5f238d898d
9beb125f3a
0fdef73ee7
178378425f
36a15406a6
62450294aa
8b958cdb61
e64d379859
5bc08f7fcb
2052b143fd
68c0bf7643
fe37f35954
31c61a2160
a1c411b23e
beeafc93c7
adb9316b4b
b1962ef279
1ccf9b0d2d
4fb1057fab
41b9b254dd
456646a20b
7ad1f24f47
9d3197913c
a9f678873c
2b76f27bfe
63392ce087
9031ab1f45
6d3fddbced
169135ffeb
e17c084893
380216baa5
1d804b1bd7
213f6baf21
34888cee48
2eba5ca2e3
d378c2bedd
1f3746f198
e04aabada4
3fe1da719d
b4690bdbec
26d3d36040
19635202ec
5c4850b277
cf4400c843
4aa4f70273
fd33f72db3
622fc74d02
b0f7e7fad7
688107bb46
6033fa460d
9928172474
4e5020162b
45e71cfabf
9e877b67cb
5c802e3727
83601a1adc
9f10d22857
6bbe358f12
b572245a89
6fb020c08d
68e67c5112
cd0f69cfaf
70c03ef3be
a506da4ba4
d4301e17e0
a239d4960d
7b17c4575d
d7c0831fff
c18573c3f7
ae61371f72
02901399fe
d5748ee3e3
e76e89466a
a102e794cd
34193add27
0129bcad2c
f37843236a
54243d7fd6
fa0bff5eb7
c20f8b556f
3eb6fa6cc1
1ea072d1e1
4a13690b46
eb6eff1e2d
47e40044ba
7b6435c77b
47155f5079
4254fc3466
692c4c4db9
3a9f506e89
f10f999f12
d690cbeeaa
093c780b2c
dcc75a40b6
ceb4e2b44f
7b6d9cebd5
940f989111
f4555b2d0a
f2b335a4af
6a464ba836
0feff1481b
4f91e9b51a
c4715175b9
242204d4df
245c9f2209
20ad3b0d17
c5895e55a0
82677a8005
8e016d076a
e6db9ec3c7
cd297ddbe1
dfb499df15
a48103224e
5168f749b8
d8d1a804e7
365cd88845
0193ea5403
16fa2a9eac
5f30b8abd2
0bab9eb298
4d72c7948f
34328b4eba
66369aeb86
bc81a17b54
492bceb10f
f85bee3c7f
add26984d1
a36cdff592
de0be64fb0
fcecfcf932
23c44460f4
9ea5fa5e80
f14743de6a
d4de502c35
db51dee9b9
502bf0b4ef
70c0a90289
fb2fda251b
51e5d7b930
fd36015ee5
f9e1dada08
816c2b207b
dc26d960fb
d270c1ed94
6662a5ea13
e2e4c67963
0776f7ee88
cb6a1b31e1
5810cc61c7
4b4e346eeb
b0a0bf0c37
e3d4c1eefd
425498e81e
662ab31106
f71a1c630e
2c27cd6384
5bdaafe521
a873dce34e
90bacdc13b
004f5b64c8
9ae615d44f
28cc811a59
f59785c26c
0b3226f737
fa98cfce52
c56006b97e
8d1b7f796e
7e6a579e1c
35a5635c29
1f180546d9
ba3ee8faaa
0b7b36c7a0
bad4ce6821
3c7007937b
f26d529ef5
368dd46a16
afe321c256
27f5bda643
8a3abeb0f6
2ddcc7c2a6
6fed3a07da
0ea37d38fa
2faa81e7fc
1628f581d1
0aceced8c2
0889be0f37
571377d697
46896c3888
b2d26edc65
59ebf68072
5747d5dca6
dd0b1cf6c4
1537951213
2544abb309
d645b95611
1f27e6acdf
d7bf2c40ee
edae90bd4a
c6ed9bf4c6
1f567f9099
088c917429
5e15481ec2
7caab2659c
18a88cc83f
8809ad1ac9
998622fa74
042f29dc6e
b8c684d6c4
a8376909df
42c1dc8855
be41e99c4a
32b2dfe20e
83c51d8a7b
7ccf6e10c7
6592c2520f
1b95091801
e8827b4637
e5a8ca98b8
2c425b9f47
05bbf8905f
4953d5a159
0848708f69
aafd8debee
02e93aa913
c0475c556c
d1573a9d31
0f129251c2
e12f691860
ead010d228
acf57478f7
199a880bf7
fadc36c9ff
cb0ff1c608
8d6bbce7fc
35de773995
dec3a07eea
7226b67d98
3f26780650
65f6248016
b52e8d2a20
f98405a2cf
98f751d882
62d3083a1c
dadabc2fa5
9b44a9933c
960d8c02dc
072ab8c357
7ad65cc512
9836a03dcb
ab51390715
790313d6aa
d3281134bc
a9f2f1f6b9
914f4a8677
cde6a2a98c
5a7ea909dd
2bb39f83e5
34b8f8a62d
37289d0e61
139ff3d178
d3decba5c8
eb2c1bb783
005f29f4a7
55b9f0e18f
c370fe83ad
5cd6d1cbab
85ebb8288c
c9ce8faa0c
f2f9c563fa
804d5043fb
9e1ad66a65
8e42484da7
030a4ceac9
cb980fa748
8778df1588
b985fa0ce1
f17f59abe7
dc7d002c00
cf2fff8ae0
bd20a2fbb3
563f5eba4d
2f5afa9fe3
bbc3977f02
ba9c53a810
47fcb9820c
c831354342
afb6dfbc5b
dda207fb96
90d008247b
1fb685ac39
c9b1403d76
492155acf3
4467d18a52
8fdf9cdfb6
3d73f0b1f9
7d9db2d05a
1ff5f8e78a
5148fc7f7f
011768c4f2
201d7853fc
3596003a08
e44f38aaa5
444426dc26
6ee14c690b
105e2a549d
4b6627f731
4905e0edd9
37cc8bf745
10c21e1546
9f1c408c6f
b9bdc00392
5f7ce77aac
f0cedbbd1c
96625b1ea1
4224a8ca35
400c394fd5
8eca3679d7
8c88d260dd
94be7fa77f
a18dcd4435
f615a353a0
2957d87ffe
752c98d897
bfe372c4f3
9fdce70cff
2ed0b84514
cd35673f1a
b11347d0dd
604c649b44
081380b57f
de7f6a56eb
057b223546
e6d81eb4f1
314c8848fc
7db87d00f2
c92ad114c6
d0b7f0a467
c227f5f3ec
b8518ae773
364fc2f67a
b9d61764a7
b3459b3b8e
8c7b3dbd74
15447e3f7d
e8e9bfc087
984dc3cdd3
3569e6b804
976fad6ac1
af33ec9573
eda4b8660a
913b05c9a7
6593e8e62a
049efe0617
0f8e634029
e10b1dfefc
715b0c8aa3
519418cdba
d28390cc11
