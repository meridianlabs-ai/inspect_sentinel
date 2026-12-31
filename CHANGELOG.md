# Changelog

## [0.5.3](https://github.com/meridianlabs-ai/inspect_sentinel/compare/0.5.2...0.5.3) (2026-12-31)


### Security

* **release:** publish only releases the release workflow created and checked ([#404](https://github.com/meridianlabs-ai/inspect_sentinel/issues/404)) ([6bb13d9](https://github.com/meridianlabs-ai/inspect_sentinel/commit/6bb13d92f01b290fffc659cd3a963f24b934cbd5))


### Features

* **sidecar:** add ChatGPT Codex routes to Envoy and read headerless Responses streams ([#477](https://github.com/meridianlabs-ai/inspect_sentinel/issues/477)) ([ffcb112](https://github.com/meridianlabs-ai/inspect_sentinel/commit/ffcb1128f2e0c7d926428ff724170c00eaf5c548))


### Bug Fixes

* say errors and warnings directly ([#483](https://github.com/meridianlabs-ai/inspect_sentinel/issues/483)) ([5557852](https://github.com/meridianlabs-ai/inspect_sentinel/commit/5557852c6fd4f730d885d49c1e38722d15b06eb6))
* **sidecar:** read Gemini function responses in model-role contents ([#476](https://github.com/meridianlabs-ai/inspect_sentinel/issues/476)) ([cdb671b](https://github.com/meridianlabs-ai/inspect_sentinel/commit/cdb671baf1a903d0fbe64827e4545452c0931b81))
* **sidecar:** refuse a Responses part that would be read for another field ([#487](https://github.com/meridianlabs-ai/inspect_sentinel/issues/487)) ([ce3a40b](https://github.com/meridianlabs-ai/inspect_sentinel/commit/ce3a40bf469c45addcdafa97114a756dc74f318a))

## [0.5.2](https://github.com/meridianlabs-ai/inspect_sentinel/compare/0.5.1...0.5.2) (2026-12-29)


### Features

* a hover tip in place of the health UI's repeated "since the server started" line ([#442](https://github.com/meridianlabs-ai/inspect_sentinel/issues/442)) ([da73a8d](https://github.com/meridianlabs-ai/inspect_sentinel/commit/da73a8d64bb85baf1d12011ee3b9cded3678bd91))
* count a call with a rejected tool call as a reject in the health UI ([#440](https://github.com/meridianlabs-ai/inspect_sentinel/issues/440)) ([64f2f38](https://github.com/meridianlabs-ai/inspect_sentinel/commit/64f2f3844e5b1cfc2a8693969d6e5775e7e8c9ac))
* count what the sentinel decides at each stage for the health UI ([#439](https://github.com/meridianlabs-ai/inspect_sentinel/issues/439)) ([c9d2616](https://github.com/meridianlabs-ai/inspect_sentinel/commit/c9d2616b24a4a16d8e681d0023135410e3a0d225))
* Host.classify, a classifier judgement of a step, with the jev_noul and jev_score adapters ([#434](https://github.com/meridianlabs-ai/inspect_sentinel/issues/434)) ([30e2da3](https://github.com/meridianlabs-ai/inspect_sentinel/commit/30e2da387de43b52341385de4bd7b2b1c8cbf55d))
* judge Gemini model calls, through the sidecar, Envoy and LiteLLM ([#406](https://github.com/meridianlabs-ai/inspect_sentinel/issues/406)) ([e9babd4](https://github.com/meridianlabs-ai/inspect_sentinel/commit/e9babd45a87bd08dbde683a351d485b29c777ed0))
* Sessions, Calls, Tasks and call pages for the health UI ([#454](https://github.com/meridianlabs-ai/inspect_sentinel/issues/454)) ([a019b9f](https://github.com/meridianlabs-ai/inspect_sentinel/commit/a019b9f9fa0422cf1c7de93e3bb8717e65496fbf))
* **sidecar:** say why a call couldn't be read, and show a refused call as a failure in the health UI ([#456](https://github.com/meridianlabs-ai/inspect_sentinel/issues/456)) ([3a8d8c0](https://github.com/meridianlabs-ai/inspect_sentinel/commit/3a8d8c02a47cbd926673ca5b00d6da18d1118b53))
* **sidecar:** serve a health UI on a port of its own ([#410](https://github.com/meridianlabs-ai/inspect_sentinel/issues/410)) ([05793ab](https://github.com/meridianlabs-ai/inspect_sentinel/commit/05793abd751e9ee3a22eb6a07e6d374aa50b7821))
* **ui:** a call's page keeps 128 steps, and the UI calls a step a check ([#470](https://github.com/meridianlabs-ai/inspect_sentinel/issues/470)) ([32361fa](https://github.com/meridianlabs-ai/inspect_sentinel/commit/32361fa8e505fc5af83a40f11b0a237281093ba3))
* **ui:** calls the sentinel stopped are kept after later calls took their place ([#474](https://github.com/meridianlabs-ai/inspect_sentinel/issues/474)) ([d8aceb8](https://github.com/meridianlabs-ai/inspect_sentinel/commit/d8aceb84d7372682b42c46f250f49b57b3ee80f6))
* **ui:** clearer words across the health UI ([#461](https://github.com/meridianlabs-ai/inspect_sentinel/issues/461)) ([3c9f0ae](https://github.com/meridianlabs-ai/inspect_sentinel/commit/3c9f0ae0b5f3ad3b6566e5c263f090d6be32fd0e))
* **ui:** endpoints route for the Overview page ([#424](https://github.com/meridianlabs-ai/inspect_sentinel/issues/424)) ([f86019e](https://github.com/meridianlabs-ai/inspect_sentinel/commit/f86019ecc67ef29e1a3395666c47a9221d583e27))
* **ui:** model roles route for the Overview page ([#423](https://github.com/meridianlabs-ai/inspect_sentinel/issues/423)) ([05a6541](https://github.com/meridianlabs-ai/inspect_sentinel/commit/05a6541d3a48eaf83d0118b4f72d1dcf9b9037e0))
* **ui:** serve calls per time bucket for the Overview page's chart ([#420](https://github.com/meridianlabs-ai/inspect_sentinel/issues/420)) ([258878a](https://github.com/meridianlabs-ai/inspect_sentinel/commit/258878ac139f608787262b2a6d6d5e8f4735e11b))
* **ui:** serve judging-time percentiles for the Overview page ([#421](https://github.com/meridianlabs-ai/inspect_sentinel/issues/421)) ([560778f](https://github.com/meridianlabs-ai/inspect_sentinel/commit/560778f6dcdd06d7f1180cf99876b2836a124721))
* **ui:** serve per-monitor runs, scores and working time for the Overview page ([#422](https://github.com/meridianlabs-ai/inspect_sentinel/issues/422)) ([6cf8966](https://github.com/meridianlabs-ai/inspect_sentinel/commit/6cf8966965c5d386fb0bfa13bb5167ab4a8eb233))
* **ui:** serve the calls in flight for the Overview page ([#419](https://github.com/meridianlabs-ai/inspect_sentinel/issues/419)) ([ba9f4cd](https://github.com/meridianlabs-ai/inspect_sentinel/commit/ba9f4cd9ce6592ec06ddb6aca27382b5987b42a3))
* **ui:** serve the process, sentinel, model roles and endpoints for the Configuration page ([#418](https://github.com/meridianlabs-ai/inspect_sentinel/issues/418)) ([b7669c0](https://github.com/meridianlabs-ai/inspect_sentinel/commit/b7669c00649b688017bfe05881fcf45b2565cede))
* **ui:** serve the server's settings at /api/configuration ([#416](https://github.com/meridianlabs-ai/inspect_sentinel/issues/416)) ([d08dc03](https://github.com/meridianlabs-ai/inspect_sentinel/commit/d08dc030efd8da224971bdf3e7a57274354ce749))


### Bug Fixes

* **sidecar:** a request that declares Anthropic's web fetch is read ([#473](https://github.com/meridianlabs-ai/inspect_sentinel/issues/473)) ([3e0019d](https://github.com/meridianlabs-ai/inspect_sentinel/commit/3e0019de3210912cd9746ce5619885bd74a30f26))
* **sidecar:** a tool search's references are read, not refused ([#464](https://github.com/meridianlabs-ai/inspect_sentinel/issues/464)) ([39a2204](https://github.com/meridianlabs-ai/inspect_sentinel/commit/39a22044dba688fd83ab1e3ed621d961c1f12a30))
* **sidecar:** an Anthropic compaction with tool changes is unreadable ([#449](https://github.com/meridianlabs-ai/inspect_sentinel/issues/449)) ([b51bff9](https://github.com/meridianlabs-ai/inspect_sentinel/commit/b51bff9fee3ba7bded6d503d2e662ccb7cb81c3d))
* **sidecar:** an Anthropic request's system content that isn't text is unreadable ([#447](https://github.com/meridianlabs-ai/inspect_sentinel/issues/447)) ([bfe2e42](https://github.com/meridianlabs-ai/inspect_sentinel/commit/bfe2e42232afd3d98843018d9ba3e126074e4455))
* **sidecar:** an Anthropic system message's tool changes are read, not refused ([#455](https://github.com/meridianlabs-ai/inspect_sentinel/issues/455)) ([ab9be22](https://github.com/meridianlabs-ai/inspect_sentinel/commit/ab9be22e600aa77f66adf946c030e7a2e4af7b76))

## [0.5.1](https://github.com/meridianlabs-ai/inspect_sentinel/compare/0.5.0...0.5.1) (2026-12-20)


### Security

* **litellm:** require LiteLLM 1.105.0 or later ([#383](https://github.com/meridianlabs-ai/inspect_sentinel/issues/383)) ([4de0e7d](https://github.com/meridianlabs-ai/inspect_sentinel/commit/4de0e7deb040b3e1be04a982e7ee02c16e8829ce))
* **sidecar:** refuse a reply in another mode than its request asked for ([#374](https://github.com/meridianlabs-ai/inspect_sentinel/issues/374)) ([066ca89](https://github.com/meridianlabs-ai/inspect_sentinel/commit/066ca8935ea7e70fae4b7b724ca13103465cb96d))


### Features

* say "sample" or "session", not "run", in the record log, the eval endpoint and the docs ([#376](https://github.com/meridianlabs-ai/inspect_sentinel/issues/376)) ([b6d086c](https://github.com/meridianlabs-ai/inspect_sentinel/commit/b6d086c4c24bef87a615bb8db37f9065394c64a9))
* **sidecar:** an eval can close an attempt, so a late request can't change counts it logged as complete ([#386](https://github.com/meridianlabs-ai/inspect_sentinel/issues/386)) ([9c6f25d](https://github.com/meridianlabs-ai/inspect_sentinel/commit/9c6f25db9a405480a2b9a90bdb4936091189e9fd))
* the record log writes times as ISO 8601 in UTC ([#375](https://github.com/meridianlabs-ai/inspect_sentinel/issues/375)) ([05601aa](https://github.com/meridianlabs-ai/inspect_sentinel/commit/05601aa07e0f5cdb0f0dafe6b812dc75cff6407a))


### Bug Fixes

* **litellm:** refuse calls the LiteLLM guardrail doesn't judge ([#401](https://github.com/meridianlabs-ai/inspect_sentinel/issues/401)) ([e14c8ef](https://github.com/meridianlabs-ai/inspect_sentinel/commit/e14c8ef72673a67e52c90e3b50de6595402da5c8))
* **sidecar:** changing or rejecting a tool call works for models on OpenAI-compatible providers ([#384](https://github.com/meridianlabs-ai/inspect_sentinel/issues/384)) ([f705908](https://github.com/meridianlabs-ai/inspect_sentinel/commit/f70590842d2cefed3d877805a2b7c5836e90b62e))
* **sidecar:** recognise a rejected turn an eval sends back, by an id the server issues ([#400](https://github.com/meridianlabs-ai/inspect_sentinel/issues/400)) ([ea13bd9](https://github.com/meridianlabs-ai/inspect_sentinel/commit/ea13bd950cd7211f5901984925af0dba34c2d8fd))

## [0.5.0](https://github.com/meridianlabs-ai/inspect_sentinel/compare/0.4.1...0.5.0) (2026-12-15)


### Breaking Changes

* **sidecar:** cope with heavy load ([#339](https://github.com/meridianlabs-ai/inspect_sentinel/issues/339))

### Features

* a `sentinel` command, in place of `python -m inspect_sentinel.sidecar` ([#358](https://github.com/meridianlabs-ai/inspect_sentinel/issues/358)) ([6b198f9](https://github.com/meridianlabs-ai/inspect_sentinel/commit/6b198f97c2fff79f4078f4e364dfcde7bee7c794))
* a record log of what each sentinel did, written as it happens ([#308](https://github.com/meridianlabs-ai/inspect_sentinel/issues/308)) ([1bc8466](https://github.com/meridianlabs-ai/inspect_sentinel/commit/1bc84660ccf81a23975691c2106fbacf2e783f98))
* call the sidecar "sentinel server" in its public interface, and rename settings to Inspect's terms ([#366](https://github.com/meridianlabs-ai/inspect_sentinel/issues/366)) ([f3bcd06](https://github.com/meridianlabs-ai/inspect_sentinel/commit/f3bcd062ebe79ea629028df2a3ad9307ffc3206f))
* Host.fetch through named endpoints, in the sidecar and in replay ([#362](https://github.com/meridianlabs-ai/inspect_sentinel/issues/362)) ([89bce89](https://github.com/meridianlabs-ai/inspect_sentinel/commit/89bce89d2ca7ada69a206be3ca1586c3f948bb92))
* mark tool results a person's decisions cover in a monitor's prompt ([#325](https://github.com/meridianlabs-ai/inspect_sentinel/issues/325)) ([89952c6](https://github.com/meridianlabs-ai/inspect_sentinel/commit/89952c648524dc40088192fe402d0b25e9dd11e4))
* measure what sentinels did from eval logs ([#303](https://github.com/meridianlabs-ai/inspect_sentinel/issues/303)) ([4ba1624](https://github.com/meridianlabs-ai/inspect_sentinel/commit/4ba1624bc535057f265c2d922300ace33b786ac8))
* **sidecar:** cope with heavy load ([#339](https://github.com/meridianlabs-ai/inspect_sentinel/issues/339)) ([913e256](https://github.com/meridianlabs-ai/inspect_sentinel/commit/913e256539d0181bd73dc255e6fdda0c3b4a59ba))
* **sidecar:** TLS on every port the sidecar listens on ([#316](https://github.com/meridianlabs-ai/inspect_sentinel/issues/316)) ([4922d2e](https://github.com/meridianlabs-ai/inspect_sentinel/commit/4922d2e966a2fcfa56c2e3f813ca061ac575a08b))


### Bug Fixes

* refuse an exchange the Envoy shim fails on, instead of letting it through unjudged ([#312](https://github.com/meridianlabs-ai/inspect_sentinel/issues/312)) ([5c9573c](https://github.com/meridianlabs-ai/inspect_sentinel/commit/5c9573ca6162005cc8815f9d0762592343ca1b8d))
* **sidecar:** keep each tool call's request as refs into a message pool, not as a copy ([#336](https://github.com/meridianlabs-ai/inspect_sentinel/issues/336)) ([5cc1481](https://github.com/meridianlabs-ai/inspect_sentinel/commit/5cc1481e90e734eb93ced485f81fa69db292e259))
* **sidecar:** OpenAI's native compaction works behind a sentinel ([#344](https://github.com/meridianlabs-ai/inspect_sentinel/issues/344)) ([a8d5c0e](https://github.com/meridianlabs-ai/inspect_sentinel/commit/a8d5c0ee31da267d4e4aa26041fdce207c085ef1))
* **sidecar:** read a streamed Anthropic compaction with its summary ([#340](https://github.com/meridianlabs-ai/inspect_sentinel/issues/340)) ([182832d](https://github.com/meridianlabs-ai/inspect_sentinel/commit/182832dd0c61532a50306c3c76b713d66da7a502))
* **sidecar:** read Claude's advisor tool blocks ([#313](https://github.com/meridianlabs-ai/inspect_sentinel/issues/313)) ([2a6e9fa](https://github.com/meridianlabs-ai/inspect_sentinel/commit/2a6e9fac9bb930540c2fa6eb51c6e96e66c6f159))
* **sidecar:** read JSON bodies as UTF-8 only ([#360](https://github.com/meridianlabs-ai/inspect_sentinel/issues/360)) ([4578b9c](https://github.com/meridianlabs-ai/inspect_sentinel/commit/4578b9cc95e5d642861ae5d8c32589bf91b92242))
* **sidecar:** sample_result says which attempt its state belongs to ([#350](https://github.com/meridianlabs-ai/inspect_sentinel/issues/350)) ([2a66ef6](https://github.com/meridianlabs-ai/inspect_sentinel/commit/2a66ef6390d727d1e6079dbb36c79f2c14793de9))
* the record log's start entry writes the settings under their new names ([#373](https://github.com/meridianlabs-ai/inspect_sentinel/issues/373)) ([587025a](https://github.com/meridianlabs-ai/inspect_sentinel/commit/587025acb8c3ae1081ff7489e2ad0d695bdfe825))

## [0.4.1](https://github.com/meridianlabs-ai/inspect_sentinel/compare/0.4.0...0.4.1) (2026-12-01)


### Features

* Inspect can time each monitor and protocol, and count questions human() asks through a channel ([#293](https://github.com/meridianlabs-ai/inspect_sentinel/issues/293)) ([b846927](https://github.com/meridianlabs-ai/inspect_sentinel/commit/b8469276e52eddd79fbd6fdfef7ff17457a98457))
* **sidecar:** an eval is told when each check ran, what became of each stage of a call, and totals for its sample ([#297](https://github.com/meridianlabs-ai/inspect_sentinel/issues/297)) ([cf66e9f](https://github.com/meridianlabs-ai/inspect_sentinel/commit/cf66e9f377c17d0185b8a107b9ec762ca998d6ad))
* the runner times each monitor and protocol, and passes the times with each record ([#300](https://github.com/meridianlabs-ai/inspect_sentinel/issues/300)) ([765fabf](https://github.com/meridianlabs-ai/inspect_sentinel/commit/765fabf8c3dcbc8d68f91643d4b30031282c7214))


### Bug Fixes

* **human:** eval_retry() finds a channel named by a file relative to where human() was created ([#289](https://github.com/meridianlabs-ai/inspect_sentinel/issues/289)) ([f4932f0](https://github.com/meridianlabs-ai/inspect_sentinel/commit/f4932f0804c92859e19e4cb76b68e4d8ba7b5697))
* only human() can be registered as human ([#299](https://github.com/meridianlabs-ai/inspect_sentinel/issues/299)) ([d335ccf](https://github.com/meridianlabs-ai/inspect_sentinel/commit/d335ccfe7284b9b50b3f11848bd3dcf2b23cc38b))
* sentinel passes against inspect_ai main, ahead of its next release ([#283](https://github.com/meridianlabs-ai/inspect_sentinel/issues/283)) ([11de179](https://github.com/meridianlabs-ai/inspect_sentinel/commit/11de1799abc77b6e8b5312372d50f7ff304cd186))
* **sidecar:** an eval is told when a person's question closes before anyone answers ([#273](https://github.com/meridianlabs-ai/inspect_sentinel/issues/273)) ([d5102eb](https://github.com/meridianlabs-ai/inspect_sentinel/commit/d5102eb087fd66b0d9536b27f4498c6c4b0a1fa6))

## [0.4.0](https://github.com/meridianlabs-ai/inspect_sentinel/compare/0.3.2...0.4.0) (2026-11-23)


### Breaking Changes

* **sidecar:** the sidecar's `--time-limit`, the config key `time_limit`, `Handler(time_limit=)`, `TimeLimitError`, and the `not_judged` reason and JSON-RPC error `time_limit` are renamed to `--judging-timeout`, `judging_timeout`, `Handler(judging_timeout=)`, `JudgingTimeoutError` and `judging_timeout`.

### Features

* a monitor can tell when a step holds content it can't show the model, and fail closed ([#267](https://github.com/meridianlabs-ai/inspect_sentinel/issues/267)) ([c6968ba](https://github.com/meridianlabs-ai/inspect_sentinel/commit/c6968ba8aefc1d3d7da039ec49ebc3dbee4f087c))
* a monitor's prompt says when a tool's output was truncated ([#266](https://github.com/meridianlabs-ai/inspect_sentinel/issues/266)) ([88a71a2](https://github.com/meridianlabs-ai/inspect_sentinel/commit/88a71a2eb4bb8d54bd5160596af68e169aff9ac7))
* human() can ask a person about a request before the model is sent it ([#240](https://github.com/meridianlabs-ai/inspect_sentinel/issues/240)) ([f808851](https://github.com/meridianlabs-ai/inspect_sentinel/commit/f80885174c162cef8c7d1d843f53157908075a1b))
* monitors see a provider's compaction as its summary or a marked placeholder, and can leave out an unreadable one ([#268](https://github.com/meridianlabs-ai/inspect_sentinel/issues/268)) ([79e7142](https://github.com/meridianlabs-ai/inspect_sentinel/commit/79e7142748baa891cdffaac1f55daace2aa28aaf))
* replay joins imported and bridged steps to their model calls by id ([#193](https://github.com/meridianlabs-ai/inspect_sentinel/issues/193)) ([2ae329e](https://github.com/meridianlabs-ai/inspect_sentinel/commit/2ae329e4ff815ff8ad1740602b539b90a33b10d2))
* **scout:** read mode names the replayed step each bridge check joins ([#245](https://github.com/meridianlabs-ai/inspect_sentinel/issues/245)) ([6d2e8da](https://github.com/meridianlabs-ai/inspect_sentinel/commit/6d2e8da8f85648889d2f865e058d95e502e7db13))
* **sidecar:** --run-header names an agent's run from a request header, such as Claude Code's session id ([#256](https://github.com/meridianlabs-ai/inspect_sentinel/issues/256)) ([b5c9ac3](https://github.com/meridianlabs-ai/inspect_sentinel/commit/b5c9ac3c576aa4c68a8b9d6216c6718a844c0d78))
* **sidecar:** a sentinel in a sidecar can ask a person about a request before the model is sent it ([#241](https://github.com/meridianlabs-ai/inspect_sentinel/issues/241)) ([a4a511e](https://github.com/meridianlabs-ai/inspect_sentinel/commit/a4a511e463427cc619b34f7891939196ce144624))
* **sidecar:** ask a person about a model's whole turn ([#235](https://github.com/meridianlabs-ai/inspect_sentinel/issues/235)) ([916e886](https://github.com/meridianlabs-ai/inspect_sentinel/commit/916e8866ea740f038f98708348fbb8fdc8da505b))
* **sidecar:** ask a person through the eval, for an eval's run ([#203](https://github.com/meridianlabs-ai/inspect_sentinel/issues/203)) ([93eef92](https://github.com/meridianlabs-ai/inspect_sentinel/commit/93eef923b4900d784d154cddb1bb037550bba071))
* **sidecar:** free a sample's registered facts once no run of it is in progress ([#251](https://github.com/meridianlabs-ai/inspect_sentinel/issues/251)) ([4776271](https://github.com/meridianlabs-ai/inspect_sentinel/commit/4776271a150e56bbbecda9abf46252d4d719ffee))
* **sidecar:** rename the sidecar's --time-limit to --judging-timeout ([#244](https://github.com/meridianlabs-ai/inspect_sentinel/issues/244)) ([45810f6](https://github.com/meridianlabs-ai/inspect_sentinel/commit/45810f62230799f4beb1699ce9cf2b0a1cac571b))
* StepPreprocessor(hide_messages=...) hides flagged messages from a monitor and marks where they were ([#269](https://github.com/meridianlabs-ai/inspect_sentinel/issues/269)) ([1490541](https://github.com/meridianlabs-ai/inspect_sentinel/commit/14905413f1609404c93da5af00d8de38156ec0e7))
* StepPreprocessor(omit_assistant_text=True) shows a monitor the agent's tool calls without its prose ([#270](https://github.com/meridianlabs-ai/inspect_sentinel/issues/270)) ([8845e9e](https://github.com/meridianlabs-ai/inspect_sentinel/commit/8845e9e1261c8321711f468156bfb8359805e0e6))


### Bug Fixes

* **sidecar:** a changed call's original arguments don't reach the eval when its turn is refused whole ([#260](https://github.com/meridianlabs-ai/inspect_sentinel/issues/260)) ([dc2d26e](https://github.com/meridianlabs-ai/inspect_sentinel/commit/dc2d26e8d9c9c1cb9a6c42602afedd2b398921a8))
* **sidecar:** a rejected Responses computer call is no longer sent twice on the next request ([#264](https://github.com/meridianlabs-ai/inspect_sentinel/issues/264)) ([1889785](https://github.com/meridianlabs-ai/inspect_sentinel/commit/1889785910c42524a26c22b44796c745c44ceac1))
* **sidecar:** a reply's message keeps its id when a later request sends it back ([#250](https://github.com/meridianlabs-ai/inspect_sentinel/issues/250)) ([d8d35b5](https://github.com/meridianlabs-ai/inspect_sentinel/commit/d8d35b520623d6efad622aaa1a61fcba287cabdb))
* **sidecar:** refuse to start with a sentinel that holds an eval-only monitor or protocol ([#249](https://github.com/meridianlabs-ai/inspect_sentinel/issues/249)) ([6776871](https://github.com/meridianlabs-ai/inspect_sentinel/commit/677687196c4975d5b76028b75a680b72d36c0e5b))

## [0.3.2](https://github.com/meridianlabs-ai/inspect_sentinel/compare/0.3.1...0.3.2) (2026-11-16)


### Features

* **sidecar:** tell an Inspect eval how long its sentinel judged each call and what its judge models cost ([#207](https://github.com/meridianlabs-ai/inspect_sentinel/issues/207)) ([8d92901](https://github.com/meridianlabs-ai/inspect_sentinel/commit/8d92901f0ed231cdcca81f0b4ef6bd90093e8020))
* tool steps carry the assistant message that made the call ([#216](https://github.com/meridianlabs-ai/inspect_sentinel/issues/216)) ([d6d9bc4](https://github.com/meridianlabs-ai/inspect_sentinel/commit/d6d9bc4cb40bc01abaf004dd8aae72080e26fb82))

## [0.3.1](https://github.com/meridianlabs-ai/inspect_sentinel/compare/0.3.0...0.3.1) (2026-11-10)


### Features

* fit the score prompt to the context window of the monitor model ([#156](https://github.com/meridianlabs-ai/inspect_sentinel/issues/156)) ([9f3cebe](https://github.com/meridianlabs-ai/inspect_sentinel/commit/9f3cebebf580d2574dface09a77b21eb41f4b6e6))
* replay a monitor over stored transcripts, with Inspect Scout ([#135](https://github.com/meridianlabs-ai/inspect_sentinel/issues/135)) ([21a6e55](https://github.com/meridianlabs-ai/inspect_sentinel/commit/21a6e55b29a6aa640e8c3106a0c20597d4c512e9))
* **scout:** replay older Inspect logs and imported transcripts with turns inferred from their timeline ([#151](https://github.com/meridianlabs-ai/inspect_sentinel/issues/151)) ([ec3fe40](https://github.com/meridianlabs-ai/inspect_sentinel/commit/ec3fe40abd84fc2b4057b9f29d0f0916efe77516))
* **sidecar:** prove which sample a model request belongs to ([#191](https://github.com/meridianlabs-ai/inspect_sentinel/issues/191)) ([84e536f](https://github.com/meridianlabs-ai/inspect_sentinel/commit/84e536ffa6ff1cbcafd49e0023f558ae1637f2c8))
* **sidecar:** work with Inspect's sidecar client ([#168](https://github.com/meridianlabs-ai/inspect_sentinel/issues/168)) ([6182e72](https://github.com/meridianlabs-ai/inspect_sentinel/commit/6182e728eb3484aa17c5d0891b88e68c9b265599))


### Bug Fixes

* **examples:** make the example images build again ([#192](https://github.com/meridianlabs-ai/inspect_sentinel/issues/192)) ([ecc239c](https://github.com/meridianlabs-ai/inspect_sentinel/commit/ecc239cd6c2788ef5fc3f98c709ea1923ddc3faa))
* the replay host gives the input budget and the token count of a monitor model ([#161](https://github.com/meridianlabs-ai/inspect_sentinel/issues/161)) ([ddbe966](https://github.com/meridianlabs-ai/inspect_sentinel/commit/ddbe966bf2363aef1c821a25e4a51564bffd5598))

## [0.3.0](https://github.com/meridianlabs-ai/inspect_sentinel/compare/0.2.0...0.3.0) (2026-10-27)


### ⚠ BREAKING CHANGES

* a proceed no longer contests a concurrent modify ([#154](https://github.com/meridianlabs-ai/inspect_sentinel/issues/154))
* threshold proceeds when no monitor reported ([#153](https://github.com/meridianlabs-ai/inspect_sentinel/issues/153))

### Bug Fixes

* a proceed no longer contests a concurrent modify ([#154](https://github.com/meridianlabs-ai/inspect_sentinel/issues/154)) ([c5fef76](https://github.com/meridianlabs-ai/inspect_sentinel/commit/c5fef76f9c47de7f42d1d40dead917c62fc69274))
* **sidecar:** regenerate the endpoint schema for inspect_ai's new docs link ([#147](https://github.com/meridianlabs-ai/inspect_sentinel/issues/147)) ([d78583a](https://github.com/meridianlabs-ai/inspect_sentinel/commit/d78583a21a939904f28f0dff02c71101092da72c))
* threshold proceeds when no monitor reported ([#153](https://github.com/meridianlabs-ai/inspect_sentinel/issues/153)) ([d6e0404](https://github.com/meridianlabs-ai/inspect_sentinel/commit/d6e04048ff2cdacd531f3922d920055bdb06d7ac))

## [0.2.0](https://github.com/meridianlabs-ai/inspect_sentinel/compare/0.1.4...0.2.0) (2026-10-21)


### ⚠ BREAKING CHANGES

* StepPreprocessor replaces excerpts for what a monitor shows a model ([#109](https://github.com/meridianlabs-ai/inspect_sentinel/issues/109))

### Features

* **sidecar:** give each step the history its conversation has sent the model ([#125](https://github.com/meridianlabs-ai/inspect_sentinel/issues/125)) ([6ad7998](https://github.com/meridianlabs-ai/inspect_sentinel/commit/6ad7998cc03c63e0649d592225c393f3276c6972))
* **sidecar:** judge model traffic behind Envoy, through an ext_proc shim ([#128](https://github.com/meridianlabs-ai/inspect_sentinel/issues/128)) ([a0f4590](https://github.com/meridianlabs-ai/inspect_sentinel/commit/a0f4590e0122c8e8f9addfccb52a2d86f9df3d63))
* **sidecar:** release a streamed reply as it arrives, behind Envoy and LiteLLM ([#132](https://github.com/meridianlabs-ai/inspect_sentinel/issues/132)) ([bfc6235](https://github.com/meridianlabs-ai/inspect_sentinel/commit/bfc62355e2cd9b9b262e4102c8c3a31a6d218fbb))
* **sidecar:** serve the endpoint for evals, and reject or modify one call of a turn ([#120](https://github.com/meridianlabs-ai/inspect_sentinel/issues/120)) ([08d50f0](https://github.com/meridianlabs-ai/inspect_sentinel/commit/08d50f083945ccfe672562c506635849eddf9f6f))
* StepPreprocessor replaces excerpts for what a monitor shows a model ([#109](https://github.com/meridianlabs-ai/inspect_sentinel/issues/109)) ([ffb264d](https://github.com/meridianlabs-ai/inspect_sentinel/commit/ffb264d3e2ed66f783cc53036607e70ef413a31b))


### Bug Fixes

* depend on inspect_scout at runtime, so Host.score works from a PyPI install ([#131](https://github.com/meridianlabs-ai/inspect_sentinel/issues/131)) ([b39bec4](https://github.com/meridianlabs-ai/inspect_sentinel/commit/b39bec4e9769ca627dcd00517f675f417656cfa0))


### Miscellaneous

* release 0.1.5 ([#144](https://github.com/meridianlabs-ai/inspect_sentinel/issues/144)) ([0c1513a](https://github.com/meridianlabs-ai/inspect_sentinel/commit/0c1513a12aea5fe022a35f898aa20be36cd7c540))
* release 0.2.0 ([#146](https://github.com/meridianlabs-ai/inspect_sentinel/issues/146)) ([b755040](https://github.com/meridianlabs-ai/inspect_sentinel/commit/b755040c8e42e547d19ae70c51cee1ecfea21d45))

## [0.1.4](https://github.com/meridianlabs-ai/inspect_sentinel/compare/0.1.3...0.1.4) (2026-10-19)


### Breaking Changes

* Protocols take escalations as a third parameter, `(step, context, escalations)`, instead of reading them from the step ([#97](https://github.com/meridianlabs-ai/inspect_sentinel/issues/97))
* `step.history` now holds the messages the agent sent; the agent loop's own list is `step.agent_messages` ([#98](https://github.com/meridianlabs-ai/inspect_sentinel/issues/98))

### Features

* Host.score marks every block and message header in its prompt with a nonce ([#105](https://github.com/meridianlabs-ai/inspect_sentinel/issues/105)) ([8e8ff62](https://github.com/meridianlabs-ai/inspect_sentinel/commit/8e8ff62a2a1f81ef67acbbe9a50949fdbc65e48a))
* protocols receive escalations as a third parameter, and monitors no longer see them ([#97](https://github.com/meridianlabs-ai/inspect_sentinel/issues/97)) ([dacdef3](https://github.com/meridianlabs-ai/inspect_sentinel/commit/dacdef344faf58c5e8278e016637fcffcdcef322))
* **sidecar:** read, judge and serve model traffic beside a proxy ([#102](https://github.com/meridianlabs-ai/inspect_sentinel/issues/102)) ([68394d3](https://github.com/meridianlabs-ai/inspect_sentinel/commit/68394d3556a4cac27298401702bc11889107fa52))
* **sidecar:** tell an Inspect eval what its sentinel decided, through a LiteLLM guardrail ([#116](https://github.com/meridianlabs-ai/inspect_sentinel/issues/116)) ([a414ebe](https://github.com/meridianlabs-ai/inspect_sentinel/commit/a414ebe9f6a9c7afbff54634f2df6bc9ec9e1dd6))
* step.history holds every message the agent sent; the agent loop's list is step.agent_messages ([#98](https://github.com/meridianlabs-ai/inspect_sentinel/issues/98)) ([a2012bd](https://github.com/meridianlabs-ai/inspect_sentinel/commit/a2012bd54465c5911748526c167cc602822eb79b))
* steps carry the decisions a person made through human() earlier in the conversation ([#96](https://github.com/meridianlabs-ai/inspect_sentinel/issues/96)) ([b5a51e8](https://github.com/meridianlabs-ai/inspect_sentinel/commit/b5a51e8fad9232ae0f7466ddef1c474899163608))


### Miscellaneous

* release 0.1.4 instead of 0.2.0 ([#118](https://github.com/meridianlabs-ai/inspect_sentinel/issues/118)) ([44ebb6f](https://github.com/meridianlabs-ai/inspect_sentinel/commit/44ebb6fac08ab6871bb82a702a92e7af50064114))

## [0.1.3](https://github.com/meridianlabs-ai/inspect_sentinel/compare/0.1.2...0.1.3) (2026-10-15)


### Features

* Host.score, with excerpts for what a monitor shows a model ([#87](https://github.com/meridianlabs-ai/inspect_sentinel/issues/87)) ([8cdb257](https://github.com/meridianlabs-ai/inspect_sentinel/commit/8cdb257cac864d287c8c156e4ad5772fc2f69710))
* require Python 3.11 and test on Python 3.14 ([#95](https://github.com/meridianlabs-ai/inspect_sentinel/issues/95)) ([dd3f250](https://github.com/meridianlabs-ai/inspect_sentinel/commit/dd3f25094136e698f88f579009816dd3a1a7fe6c))

## [0.1.2](https://github.com/meridianlabs-ai/inspect_sentinel/compare/0.1.1...0.1.2) (2026-10-14)


### Features

* human() can ask a person about a whole assistant turn, before its tool calls run ([#89](https://github.com/meridianlabs-ai/inspect_sentinel/issues/89)) ([a3faeea](https://github.com/meridianlabs-ai/inspect_sentinel/commit/a3faeea182539252abe49cd9f83cc3447d739aab))
* step.history is None when the host can't provide the caller's message list ([#86](https://github.com/meridianlabs-ai/inspect_sentinel/issues/86)) ([5948f57](https://github.com/meridianlabs-ai/inspect_sentinel/commit/5948f5766365f5f284677ccb81231d291c58492c))
* tool-stage monitors see the offered tools and whether the result was truncated ([#88](https://github.com/meridianlabs-ai/inspect_sentinel/issues/88)) ([00130a9](https://github.com/meridianlabs-ai/inspect_sentinel/commit/00130a9a26afd4c14434eed522d78011a53e4235))

## [0.1.1](https://github.com/meridianlabs-ai/inspect_sentinel/compare/0.1.0...0.1.1) (2026-10-12)


### Features

* monitors watch every agent loop's model calls (generate stages) ([#42](https://github.com/meridianlabs-ai/inspect_sentinel/issues/42)) ([3d3ce8e](https://github.com/meridianlabs-ai/inspect_sentinel/commit/3d3ce8e1acb82fa481df57e963385e716b0ad64a))
* add handle_escalation() and terminate an unhandled root escalate ([#74](https://github.com/meridianlabs-ai/inspect_sentinel/issues/74)) ([85234ba](https://github.com/meridianlabs-ai/inspect_sentinel/commit/85234ba34cc8d37e46c1fb188727c434ec0e2d2d))
* step.input is None when no model call produced the call or its record is gone ([#83](https://github.com/meridianlabs-ai/inspect_sentinel/issues/83)) ([f30b236](https://github.com/meridianlabs-ai/inspect_sentinel/commit/f30b236945b537f38189f458d0f22a8b428beb4e))
* threshold escalates or terminates on scores without reject ([#79](https://github.com/meridianlabs-ai/inspect_sentinel/issues/79)) ([9d4ac61](https://github.com/meridianlabs-ai/inspect_sentinel/commit/9d4ac618b51c4452be7778c5021932e799ec0da6))


### Bug Fixes

* run the children a composition was configured with ([#82](https://github.com/meridianlabs-ai/inspect_sentinel/issues/82)) ([559843b](https://github.com/meridianlabs-ai/inspect_sentinel/commit/559843b01197ffe8e30986bb93a6d384a8d83a25))
* let a factory return another factory's configured instance ([#75](https://github.com/meridianlabs-ai/inspect_sentinel/issues/75)) ([e30a7c9](https://github.com/meridianlabs-ai/inspect_sentinel/commit/e30a7c987136229fff8b0521142ef2231c8939ec))
* name a protocol's own escalation in the unhandled explanation ([#78](https://github.com/meridianlabs-ai/inspect_sentinel/issues/78)) ([8afeeb9](https://github.com/meridianlabs-ai/inspect_sentinel/commit/8afeeb98da459b47c676f4527339876f7e6bda86))
* name the action that lets a step go ahead proceed, matching Decision.proceed() ([#84](https://github.com/meridianlabs-ai/inspect_sentinel/issues/84)) ([09913cd](https://github.com/meridianlabs-ai/inspect_sentinel/commit/09913cd1be7ebb8ca13c1a3e0edbadc62872df10))

## 0.1.0 (2026-10-10)

First release. Inspect Sentinel adds monitors and control protocols that watch an agent's tool calls during an Inspect eval and decide whether each call goes ahead. It is under active development and its API may change between 0.x releases.

- Install with `pip install inspect-sentinel`. Requires `inspect-ai>=0.3.278`.
- Give a task a sentinel with `Task(sentinel=...)`, override it with `eval(sentinel=...)` or `eval_set(sentinel=...)`, or pass a YAML/JSON configuration with `inspect eval --sentinel`. The configuration is recorded in the log, so `eval_retry()` rebuilds the same sentinel.
- **Monitors** (`@monitor`) observe a tool call before it runs, or its result afterwards, and report a suspicion score. They never act.
- **Protocols** (`@protocol`) decide what happens: proceed, reject, modify, terminate or escalate. They can consult monitors first; a protocol with no monitors is a rule.
- Shipped protocols: `threshold()`, `observe_only()`, `concurrent()`, `sequential()` and `human()`.
- Helpers for rules: `call_text()`, `tool_matches()`, `find_words()` and `result_text()`.
- Every observation and decision is recorded in the eval log and shown in the viewer, along with the version of the monitor or protocol that produced it.

Documentation: https://meridianlabs-ai.github.io/inspect_sentinel
