/* Real H100-signed .bxreceipt samples and H100 <-> x86 CPU matrix results (docs/MULTIMODEL_RESULTS.md). */
window.BITEXACT_MATRIX = [
  {
    "model": "Llama-3.2-1B",
    "arch": "llama",
    "cublas": "VERIFIED (284.0 ms / 32 tok)",
    "cpu": "VERIFIED (6.83 s / 32 tok)",
    "exact_err": "4.26e-05 (top1 100%)",
    "bf16_err": "2.55e-02 (top1 92.3%)",
    "tamper": "100% caught"
  },
  {
    "model": "Llama-3.1-8B",
    "arch": "llama",
    "cublas": "VERIFIED (374.5 ms / 16 tok)",
    "cpu": "VERIFIED (24.93 s / 16 tok)",
    "exact_err": "3.70e-05 (top1 100%)",
    "bf16_err": "2.06e-02 (top1 100.0%)",
    "tamper": "100% caught"
  },
  {
    "model": "Qwen2.5-1.5B-Instruct",
    "arch": "qwen2",
    "cublas": "VERIFIED (411.6 ms / 32 tok)",
    "cpu": "VERIFIED (6.84 s / 32 tok)",
    "exact_err": "7.70e-05 (top1 100%)",
    "bf16_err": "2.13e-01 (top1 96.2%)",
    "tamper": "100% caught"
  },
  {
    "model": "Qwen2.5-7B-Instruct",
    "arch": "qwen2",
    "cublas": "VERIFIED (334.8 ms / 16 tok)",
    "cpu": "VERIFIED (30.57 s / 16 tok)",
    "exact_err": "8.52e-05 (top1 100%)",
    "bf16_err": "4.27e-01 (top1 91.9%)",
    "tamper": "100% caught"
  },
  {
    "model": "Qwen3-1.7B",
    "arch": "qwen3",
    "cublas": "VERIFIED (494.3 ms / 32 tok)",
    "cpu": "VERIFIED (7.69 s / 32 tok)",
    "exact_err": "3.07e-04 (top1 100%)",
    "bf16_err": "6.30e-02 (top1 96.2%)",
    "tamper": "100% caught"
  },
  {
    "model": "Qwen3-4B-Instruct-2507",
    "arch": "qwen3",
    "cublas": "VERIFIED (501.7 ms / 16 tok)",
    "cpu": "VERIFIED (17.71 s / 16 tok)",
    "exact_err": "2.70e-04 (top1 100%)",
    "bf16_err": "4.31e-02 (top1 100.0%)",
    "tamper": "100% caught"
  },
  {
    "model": "Qwen3-8B",
    "arch": "qwen3",
    "cublas": "VERIFIED (499.4 ms / 16 tok)",
    "cpu": "VERIFIED (24.48 s / 16 tok)",
    "exact_err": "3.52e-04 (top1 100%)",
    "bf16_err": "4.82e-02 (top1 100.0%)",
    "tamper": "100% caught"
  }
];
window.BITEXACT_SAMPLES = [
  {
    "label": "Llama-3.2-1B (H100 \u00b7 32 tok)",
    "receipt": {
      "attestation": {
        "alg": "ed25519",
        "signature_hex": "ec4578c312d32313368dd84d182269b9a52c6a692ee816a9d33b98bedb165aa29dc9fc0a1f36aa2db83bb19cf5351f1c9d47281c48aae82932af30b7add6eb03",
        "signer_pubkey_hex": "294756c49204c536f6469b6af87111924a58068ecaf6f99a0c368d24fab98f35"
      },
      "created_at": "2026-12-05T04:04:00Z",
      "execution": {
        "bounds_checked": true,
        "engine_version": "0.1.0",
        "git_rev": null,
        "logits_merkle_root": "d0c147367b6cfeb7aae1ac7bd8df608426d2830e09d33fe20ef07a5ff4405177",
        "logits_row_hashes": [
          "ebfc279139bf9ab18d38f102aa3bd84b92a82209062c95c671965bf7f3b293f7",
          "9247004c1e60b2412f522bd05b9bb6da018ad22158b5e81fee2760272bbf3287",
          "c024ac1ff593354970f4f6eafc6b760052385e68fbeb2b18258a3c2689826e8c",
          "60100686d8498c51f85a4f2808cc43cb3cb7d40eeddb7093e5b9e7ac4232e76a",
          "09fb6eba6f9b6a7d1e1786b7d57da52cbd2bd2b9d49806a0c28848d835a7016c",
          "cbc0b83d9af2e0da5d4a1906b874dfab6eac9096edc7e27c699f595058ca4e30",
          "705177711a1c53ad3b4384e4b5dd566e849e77088a2f8750841b5c158ab78018",
          "7c515f1170e959eb27b1fd73de6b0010d2ea24cd71432574f3c2391cdc4c8efb",
          "c0ff00fde49dff7bef63ca188bc6c0470c218f12ba36f4abaaf7b10d48764dc6",
          "d227c6be5acbcce6fbe190e03be7c203ba46dc80bb44a2f536de2ede1c9b5c03",
          "fc456f0d51b25724c5a17c849b3f8db77aae2735eb91eab03ce5ca8de8257b48",
          "ba0e1c4162fea6ff77dbb3110ece377856650e54a61ef2fc8cb031101058c414",
          "92fc644e1d58169c6d6b0d9dd5b138839b9f5d699bc2652fe7aa31cdb4426eee",
          "dceef0ecc144722e693d96f782d6104d098bc6b417aecdd066710675b81a1fb8",
          "3bc7678a59e33739134aa699c268b5eeeadfac90212bc1f79d808ef182d1d5a9",
          "0515bc0c5e0632f65213ce7ae4a477689b3870d352feb4e539e4a753de00b6ee",
          "0c0781bf67608117cd2a5e229242a503726b1ee22d706c563ae14bcce75ccdf1",
          "e6bff6cdbbf96b10b7248a90fb8d35fb8a678bf896576c3f295ce35120abc194",
          "b591750a603e1ea2d497bbfb219905da72a5ebfb3290a46f534212d263d922df",
          "7fa002aed0b2d61dca3b60e27b317914e0ebdb01196892b45732c5767515192b",
          "7520e787948bb071a9c0c02a89876d332161b85e99409330000708560760abd0",
          "6023c0405c7e51d1be9a4d2757b67bc10e9e189cd4bba2c450fff3ca8cea474d",
          "6c02998ade8fb47b12f6c5063327463bbf3fa09a9c69e0985680221a72cb77fe",
          "9f896ffaf507ad0ce5b5d95b381b89142899942bd4429a52596e3178fcf43863",
          "3f405af27ae51deb2c1380ccb72b94ab415abda3815d3b261218786eb0eda3b0",
          "4ae5fcd252d969cb2faf8df7e0f8f8d58c7db17a10c9fd3ef90344359f62c3b3",
          "97edb2d4e1fa53867645cb06c504b3d161360e1cf036f431f22c8e7bd7c0de44",
          "4c6daa3a5f154855c72a6f9e0eb2b5626c4c1355e0afe5671bd4a540ff0955cd",
          "f38842945c106bfcbaa0536125932c66dd0ad38580306044105c7f9b2ea35b67",
          "cd881cd620f2e08c8c42856581a17b614b743f54f78f47e3edebbd8765754058",
          "826334db7d90d184bb9a3f82b0a153a5b7258ad19438f8023596a1bf85ca26f1",
          "9711aa7755dd30195a5f2a9f8e8047a4bbbc92bb8e813db1849b4fccfea2e32d"
        ],
        "merkle_alg": "sha256-rfc6962",
        "token_ids": [
          320,
          2675,
          1253,
          1005,
          279,
          2768,
          31743,
          311,
          1520,
          499,
          449,
          701,
          3575,
          25,
          578,
          2694,
          315,
          1403,
          26864,
          374,
          459,
          7698,
          13,
          578,
          2694,
          315,
          1403,
          19596,
          16983,
          5219,
          374,
          264
        ]
      },
      "model": {
        "arch": "llama",
        "constants_schema": "bitexact.constants.v1",
        "constants_sha256": "91eeb6d3d576a5410bca0f064ba1af34b7f504d36bc45d08ba9897f2d0bb6974",
        "mode": "exact",
        "model_id": "Llama-3.2-1B",
        "weights_sha256": "516e200568f002060f269281bcb62caee1bac20741918dbcfa305bd77db86fb7"
      },
      "receipt_id": "23a78a5f-9bd5-4dc7-9758-7bdc0e1731ed",
      "request": {
        "max_new_tokens": 32,
        "prompt_sha256": "02acca5b4577718a42c66ee96804421252fd7f176e5c8133c1877535ff4564a0",
        "prompt_token_ids": [
          128000,
          849,
          21435,
          3094,
          555,
          3094,
          3249,
          7698,
          5369,
          374,
          70003,
          1418,
          40135,
          12,
          23952,
          19596,
          16983,
          5369,
          374,
          539,
          13
        ],
        "sampling": {
          "seed": 42,
          "temperature_den": 10,
          "temperature_num": 7,
          "top_k": 40,
          "top_p_den": 10,
          "top_p_num": 9
        }
      },
      "schema": "bitexact.receipt.v1"
    }
  },
  {
    "label": "Llama-3.1-8B (H100 \u00b7 16 tok)",
    "receipt": {
      "attestation": {
        "alg": "ed25519",
        "signature_hex": "3640e101d77484629edca2ddc9a65cc9a4199101d3e1a0cc8478c47e735883ac9a80bd80e85076ff4064fdf5af022f9ec35cb2d236489556a5139de9b4e16b02",
        "signer_pubkey_hex": "523d0450671e400a51e0fcd29dd37ad54c13736dd6439cd11740f3e01b4ba18a"
      },
      "created_at": "2026-12-05T04:23:37Z",
      "execution": {
        "bounds_checked": true,
        "engine_version": "0.1.0",
        "git_rev": null,
        "logits_merkle_root": "293c1a7f013ec12b7a8fd8a3a026a0dfc19c38dc24ac55ef82fc5cd33fcec67c",
        "logits_row_hashes": [
          "e307a6fd124eb7a2b411a02a59b4d76041b7b22bf70ce2f8eaa7a11a911024a9",
          "2ffa8919850c4a9ae6ad49a99b0063361a7efcb69766fd8d16bc6412014ff72b",
          "3bfd1a60afc2645108e8b4c47f2522c31da9908048d4e772ae0967d7d8374a0e",
          "73d4c2c16abc30637ccb05903d5153207f736498db2e9a7b76b37a992dd53827",
          "954ca79d535f1d4905d326c45757ec643b39d155e51f876cd541079462b6c503",
          "c623566b1af4f51c3f3d9db85175b84e5dd1bb2a5446b69f89a6df8339802793",
          "73f86cc540dfad6cd33c16574e9cc7da9cd2bfeee68274d066d112cc4472123b",
          "250c1b12a5bb02fd11a7815d9e6ff1bcfc2f99e13a93b0aec5f81e63bc303c4f",
          "2a7e58a7446be1e746187c540003dcb133420e0bfb635a44afaa6fc6e6a571d3",
          "6e53d2e53cc1c24dc0cf2d70d653d1ce52ea05b085927da8cb1fe738e18fce26",
          "f66f4ab2a6227ffcb9ad27bd2bf9a60aad9c6cbeefe7c15af126c12700a7c5ae",
          "2d3311246d664ce91414cf4fe00e896a8e2cac726c9afc7a3167941b7c41bf38",
          "715859eb7e570102871f58dd9c59fbc33c785b6349f02114eec80f20c48b7cc7",
          "7482aaf7aac5e44f1a3dfa3c91be20a2bbb5eb7b2d95c98919a694831a7bf7c7",
          "247cc0434ba6addb684adf3fef7c1e8e8d0a2bc05ac42a1fd720a87461267166",
          "85208c3ade41978f6a9be04847959915cbbf18b59edff2d3b96a8b26a055e6b9"
        ],
        "merkle_alg": "sha256-rfc6962",
        "token_ids": [
          320,
          2675,
          1253,
          1005,
          279,
          2768,
          6012,
          315,
          5369,
          25,
          320,
          64,
          8,
          220,
          15,
          489
        ]
      },
      "model": {
        "arch": "llama",
        "constants_schema": "bitexact.constants.v1",
        "constants_sha256": "2f02ac8e43f08ac337b397d18fc740eb48dca27158c62ef742fbd4a9e729bfa9",
        "mode": "exact",
        "model_id": "Llama-3.1-8B",
        "weights_sha256": "d669d8c229313de56385157823601cb041c07436253b917c5dde78bf9b3fb530"
      },
      "receipt_id": "9eeeba4a-1bc9-4492-8a84-89af5912ae8d",
      "request": {
        "max_new_tokens": 16,
        "prompt_sha256": "02acca5b4577718a42c66ee96804421252fd7f176e5c8133c1877535ff4564a0",
        "prompt_token_ids": [
          128000,
          849,
          21435,
          3094,
          555,
          3094,
          3249,
          7698,
          5369,
          374,
          70003,
          1418,
          40135,
          12,
          23952,
          19596,
          16983,
          5369,
          374,
          539,
          13
        ],
        "sampling": {
          "seed": 42,
          "temperature_den": 10,
          "temperature_num": 7,
          "top_k": 40,
          "top_p_den": 10,
          "top_p_num": 9
        }
      },
      "schema": "bitexact.receipt.v1"
    }
  },
  {
    "label": "Qwen2.5-7B-Instruct (H100 \u00b7 16 tok)",
    "receipt": {
      "attestation": {
        "alg": "ed25519",
        "signature_hex": "73adbad606d451dfa10361b9730bd6d701ec843361160fb3d67b405ac6943be0a387504576a836466c12a1df9b3da3dbdd6180a37de4ff0fe6d90dbd62927008",
        "signer_pubkey_hex": "1674eb5f5beeaee77abce2e81dc525a8cf9d21aa27bac189d164eb07687c597b"
      },
      "created_at": "2026-12-04T23:54:17Z",
      "execution": {
        "bounds_checked": true,
        "engine_version": "0.1.0",
        "git_rev": null,
        "logits_merkle_root": "978b07e9aec4b80a8c1d9d877d5ba3d0f7230542d0e2378409bcc0efade01f1e",
        "logits_row_hashes": [
          "908c58ecb3488977abfbaf59b3f57db7f2c49df90add3568478886133986f0f9",
          "5d3e08b1d7a568054160ddf241858088406b953965bac242cf5a9e691425c925",
          "b5780a90de1a43c7ec6e0bb32765bd2804ec4fd04cfcac7334906f85f5674e8c",
          "5f58d3fa1793ea537d808ce0319eb796deff5e1dc492509f16ff4caf2b02c353",
          "f6f4cbef8d0952afd8ceae5eddc86aa18e4cb548d992895c6c2c4499294ed6ce",
          "05f7bba37abb30062e23aa748e2a234105b99678f2f9be57141e49b9f18ebb60",
          "4114feb5513d784c7fad2e51b491eff828b57df611c4d70e3120ced65e4d375e",
          "ce9f35e0b07ec504644358ef88302424cda0cdf5d8c63238524a0786d4adc7c4",
          "3825269ed09fdb58f019dd20299193f6cf75fecbe358f3c6b13d602f439fd5c9",
          "c3c0ea1e6d5c96463ce94414d979150be28bf5f207931572da1ef57307da4bf9",
          "37e7fc69fbbc1823e232d6bca49adefa70ca10c336e844b0c210af39b2050057",
          "d58890463e7cf7d9118a6717d173dd686bba30937b978a1a49f3d3b78acb1dd4",
          "ce6df8c5463ea503effca1b3ceeb731c584faab8e61f2a95f0329bbb238c5e27",
          "2f0355d347d4d2070e5bc62ef35c878de4da7f1878741d933b091cdf76ffff15",
          "7e654703ffbfdc5d701f22da68392ea642740dbb37138361eb5dddc87829771b",
          "614e8fe3d8a31b193b0183b41db579614b06ea6604da7bc80df1371a2e47c956"
        ],
        "merkle_alg": "sha256-rfc6962",
        "token_ids": [
          576,
          1376,
          11799,
          304,
          862,
          43613,
          323,
          7525,
          429,
          5240,
          419,
          6672,
          304,
          4097,
          43415,
          1265
        ]
      },
      "model": {
        "arch": "qwen2",
        "constants_schema": "bitexact.constants.v1",
        "constants_sha256": "66db838f72bcc0d0f948f3e9c95ba85eda431978496a852169533688df47ca37",
        "mode": "exact",
        "model_id": "Qwen2.5-7B-Instruct",
        "weights_sha256": "90ff401164cf81b2e4a5d6dd814ad439f5df6ac6f923c234c3fb9e003db0ddd4"
      },
      "receipt_id": "4c0c4f12-72af-49c0-a22c-0377b8e4b641",
      "request": {
        "max_new_tokens": 16,
        "prompt_sha256": "aee07a590a5a284bca29290af8df1bbb17f9813ce5aa8033359aeb4b59cef06b",
        "prompt_token_ids": [
          840,
          20772,
          3019,
          553,
          3019,
          3170,
          7546,
          5256,
          374,
          68903,
          1393,
          39035,
          12,
          22,
          20,
          19,
          19057,
          16574,
          5256,
          374,
          537,
          13
        ],
        "sampling": {
          "seed": 42,
          "temperature_den": 10,
          "temperature_num": 7,
          "top_k": 40,
          "top_p_den": 10,
          "top_p_num": 9
        }
      },
      "schema": "bitexact.receipt.v1"
    }
  },
  {
    "label": "Qwen3-8B (H100 \u00b7 16 tok)",
    "receipt": {
      "attestation": {
        "alg": "ed25519",
        "signature_hex": "80c5fe70bb7f25ce22603c17044f868c3eb557f32e071e1bb94c387417ff95d47da65bd09f7037fdd52d28be23390bc5cf26a25b2b7f36edc8e92acde7cf2302",
        "signer_pubkey_hex": "2c3ac7b0e8142abd46bb8c424247c5d3ea9a6615211839b9f54156490851fd4c"
      },
      "created_at": "2026-12-05T04:23:32Z",
      "execution": {
        "bounds_checked": true,
        "engine_version": "0.1.0",
        "git_rev": null,
        "logits_merkle_root": "5feb5e612324344eba80d6deaef87a52586f5a9cdd9dcc29a2955b27cfc4c2f0",
        "logits_row_hashes": [
          "97eb1974120efd7dbc7f28a564bdbc276b2a3a0c39bbed0a215616dab24e43c2",
          "610738c3915fea41d8dd8bb7e51e9405dbfd46f3ea3a002e619873308fb88174",
          "e93c0e0db276ecf0b4b58476b74f9656e134c5e8a410db3f6de8b5f132608fad",
          "32e96da737c3e75bc7d0d42d193a44cfa7fe8504d5a4816441bba99680dc2893",
          "e7fb490e8b31dd8cede7aed48c1902b23cba5f9eb05f644f7cfa487e3698d43e",
          "b814eb14cf982bf66dce5ab3c6f9e1c356b627af64e4705cb6c1adc417c8745b",
          "3f285f005160ae4804c6d7c496c6ed824f524ad82f76f0a1c2cf54f7ad723fbf",
          "1c0d1bb402cbc51a0c1ae24622bcbca2438358f685e07cea1b371f8013218a74",
          "fc7fb60976faa5e00775507c930ebd603831e4c29521a15b96581196f91e83d3",
          "0830d6657b027c8cdbc3a5166663a4cb748807f9873c8d098d7deed7e7fa07d0",
          "5888f28fa2ef86c88a593eb440bad78cb1648dc2eec27874803344754ed988ba",
          "8fc425a0381ca264670e290976ef95ba880a98676f184e5753e390d79084ab2e",
          "bf1d59ec60669d0fb6f2fc8329347f6ffc85992068f57f7889986ffd92c5f571",
          "0b8eb5b36d630302eec9a7836d39a4cfca2a7fa365697a54a4c987284c4c29b0",
          "b2215aebc6c617912e93bc8531cc6a570e579f30dfa30632d62a5451ad6a21bb",
          "770c290f8d0be081532c593cd0b5b732a9f23007ef6b74c0f43bdb884f7f0831"
        ],
        "merkle_alg": "sha256-rfc6962",
        "token_ids": [
          7281,
          11,
          10339,
          279,
          6672,
          1948,
          279,
          4097,
          43415,
          315,
          7546,
          323,
          19057,
          16574,
          5256,
          11
        ]
      },
      "model": {
        "arch": "qwen3",
        "constants_schema": "bitexact.constants.v1",
        "constants_sha256": "8b56fee45753dd99b349cd842f000735690c8d565c1772859eb25839ec8b5357",
        "mode": "exact",
        "model_id": "Qwen3-8B",
        "weights_sha256": "df441f7dbebce6d9df191e8f60c50c7be139b5b58393eb59d6a78744c6aa0c01"
      },
      "receipt_id": "d3151325-797f-456b-ae21-87b64ef8f58f",
      "request": {
        "max_new_tokens": 16,
        "prompt_sha256": "aee07a590a5a284bca29290af8df1bbb17f9813ce5aa8033359aeb4b59cef06b",
        "prompt_token_ids": [
          840,
          20772,
          3019,
          553,
          3019,
          3170,
          7546,
          5256,
          374,
          68903,
          1393,
          39035,
          12,
          22,
          20,
          19,
          19057,
          16574,
          5256,
          374,
          537,
          13
        ],
        "sampling": {
          "seed": 42,
          "temperature_den": 10,
          "temperature_num": 7,
          "top_k": 40,
          "top_p_den": 10,
          "top_p_num": 9
        }
      },
      "schema": "bitexact.receipt.v1"
    }
  }
];
