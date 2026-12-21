#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Deterministic, offline quality-regression dataset for uStrata (Phase 1)."""

# (a) Teacher-forced NLL / perplexity held-out samples (English, Code, Non-English)
NLL_SAMPLES = {
    "en_systems": (
        "Modern heterogeneous inference engines partition sparse Mixture-of-Experts weights across "
        "host DRAM and device VRAM. When a discrete GPU has only four gigabytes of GDDR6 and sits "
        "behind a PCIe Gen3 x4 link delivering 3.2 GB/s of sustained DMA throughput, hiding expert "
        "transfer latency requires overlapping asynchronous host-to-device copies with CPU-side "
        "quantized dot products on physical cores. During prompt prefill, layer-major execution "
        "streams each layer's routed experts once across a large super-chunk rather than reloading "
        "weights for every 1024-token chunk, shifting the bottleneck from PCIe bandwidth to FP16 "
        "matrix multiplication on the compute units."
    ),
    "code_py_cpp": (
        "def binary_search_left(arr: list[int], target: int) -> int:\n"
        "    lo, hi = 0, len(arr)\n"
        "    while lo < hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if arr[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid\n"
        "    return lo\n\n"
        "template <typename T>\n"
        "struct RingBuffer {\n"
        "    std::vector<T> data;\n"
        "    size_t head = 0, tail = 0, cap = 0;\n"
        "    explicit RingBuffer(size_t n) : data(n), cap(n) {}\n"
        "    bool push(const T& v) {\n"
        "        size_t next = (head + 1) % cap;\n"
        "        if (next == tail) return false;\n"
        "        data[head] = v; head = next; return true;\n"
        "    }\n"
        "};\n"
    ),
    "multilingual": (
        "Français: L'optimisation des modèles de langage locaux sur des cartes graphiques à mémoire "
        "limitée repose sur une gestion rigoureuse du cache d'experts et des transferts DMA.\n"
        "Español: La cuantización de baja precisión permite ejecutar modelos dispersos de gran tamaño "
        "sin sacrificar significativamente la coherencia semántica ni la precisión sintáctica.\n"
        "Deutsch: Eine deterministische Qualitätsprüfung mit feste Prompts erkennt numerische Abweichungen "
        "frühzeitig, bevor neue Kernel-Optimierungen zusammengeführt werden.\n"
        "日本語: 限られたビデオメモリ環境で大規模な混合エキスパートモデルを高速に推論するためには、"
        "計算とデータ転送の高度なオーバーラップが不可欠です。"
    ),
}

# Long document base for >=3072-token teacher-forced prefill-until test (exercises layer-major vs chunked)
LONG_NLL_PARAGRAPHS = [
    "Section A: On an AMD Radeon RX 6400 (gfx1034, 12 compute units, 4080 MiB GDDR6), the Linux KFD driver exposes 4056 MiB of usable VRAM and all 12 compute units without WDDM reservation overhead. ",
    "Section B: Qwen4-35B-A3B uses 40 layers combining 30 Gated DeltaNet recurrent layers and 10 Quadratic Sparse Attention layers, wrapped in 4-stream Hyper-Connections with 256 routed experts per layer. ",
    "Section C: Pinned host memory via hipHostRegister PORTABLE enables sustained 3.19 GB/s DMA over PCIe 3.0 x4, while three physical Haswell cores evaluate quantized IQ2_S and IQ3_S experts in parallel. ",
    "Section D: Speculative decoding with a single-layer MTP drafter (--spec 2) amortizes expert fetches across two candidate tokens while keeping the routed union small enough to avoid cache thrashing. ",
    "Section E: Reproducible benchmarking requires disabling prompt caching (--prompt-cache 0), pinning CPU governors to performance, forcing GPU DPM to high, and verifying zero kernel dmesg faults. ",
]

# (b) 30 fixed prompts for greedy-output comparison
GREEDY_30 = [
    "Write a Python function to reverse a singly linked list iteratively.",
    "Compute 17 * 29 + 144 / 12 step by step and give the final integer.",
    "Explain the difference between a mutex and a semaphore in two sentences.",
    "Write a SQL query to count orders per customer_id where status = 'paid' and total > 100.",
    "Translate to French: The battery is fully charged and ready for departure.",
    "What is the time complexity of heapsort in the worst case and why?",
    "Write a bash command to list all .log files modified in the last 24 hours under /tmp.",
    "State Bayes' theorem and define each term concisely.",
    "Fix the bug in this C code: int sum(int *a, int n) { int s; for (int i = 0; i <= n; i++) s += a[i]; return s; }",
    "List the seven layers of the OSI model from bottom to top.",
    "Write a regex that matches ISO-8601 dates of the form YYYY-MM-DD.",
    "Explain what happens during a TCP three-way handshake.",
    "Convert the binary number 10110110 to decimal and hexadecimal.",
    "Summarize the difference between L1, L2, and L3 CPU caches.",
    "Write a Rust function that returns the median of a non-empty slice of f64 values.",
    "What causes a page fault in virtual memory, and how does a minor fault differ from a major fault?",
    "Give three concrete examples of idempotent HTTP methods.",
    "Derive the derivative of f(x) = x^3 * ln(x) with respect to x.",
    "Write a Python generator that yields Fibonacci numbers indefinitely.",
    "Explain how copy-on-write works after fork() on Linux.",
    "Translate to Spanish: Please verify the checksum before extracting the archive.",
    "What is the difference between inner join and left outer join in relational databases?",
    "Write a C++ constexpr function to compute the greatest common divisor of two integers.",
    "Explain why floating-point addition is not strictly associative.",
    "Provide a valid Dockerfile snippet that installs curl on alpine:3.20 and runs a healthcheck.",
    "How does rotary position embedding (RoPE) preserve relative position information?",
    "Write a short haiku about winter rain on a quiet mountain trail.",
    "Explain the purpose of a write-ahead log (WAL) in a storage engine.",
    "Convert 98.6 degrees Fahrenheit to Celsius and Kelvin.",
    "Name four differences between RISC and CISC instruction set architectures.",
]

# (c) 20 tool-call JSON schemas (OpenAI function-calling schema + user prompt)
TOOL_SCHEMAS_20 = [
    {
        "id": "t01_weather",
        "user": "Check the weather in Tokyo in celsius.",
        "tool": {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    },
                    "required": ["city", "unit"],
                },
            },
        },
    },
    {
        "id": "t02_sql_query",
        "user": "Run a read-only SQL query to fetch the 5 newest users from the users table.",
        "tool": {
            "type": "function",
            "function": {
                "name": "run_sql",
                "description": "Execute a read-only SQL query.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "limit": {"type": "integer"},
                    },
                    "required": ["query", "limit"],
                },
            },
        },
    },
    {
        "id": "t03_create_ticket",
        "user": "Create a high-priority bug ticket titled 'GPU memory leak on cancel' assigned to alice.",
        "tool": {
            "type": "function",
            "function": {
                "name": "create_ticket",
                "description": "Create an issue tracker ticket.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "priority": {"type": "string", "enum": ["low", "medium", "high", "critical"]},
                        "assignee": {"type": "string"},
                    },
                    "required": ["title", "priority", "assignee"],
                },
            },
        },
    },
    {
        "id": "t04_send_email",
        "user": "Email ops@example.com with subject 'Deploy Complete' and body 'v0.10.1 is live'.",
        "tool": {
            "type": "function",
            "function": {
                "name": "send_email",
                "description": "Send an email message.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "to": {"type": "string"},
                        "subject": {"type": "string"},
                        "body": {"type": "string"},
                    },
                    "required": ["to", "subject", "body"],
                },
            },
        },
    },
    {
        "id": "t05_convert_currency",
        "user": "Convert 250.5 USD to EUR.",
        "tool": {
            "type": "function",
            "function": {
                "name": "convert_currency",
                "description": "Convert an amount between currencies.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "amount": {"type": "number"},
                        "from_currency": {"type": "string"},
                        "to_currency": {"type": "string"},
                    },
                    "required": ["amount", "from_currency", "to_currency"],
                },
            },
        },
    },
    {
        "id": "t06_read_file",
        "user": "Read lines 10 through 50 of /etc/fstab.",
        "tool": {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a line range from a file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start_line": {"type": "integer"},
                        "end_line": {"type": "integer"},
                    },
                    "required": ["path", "start_line", "end_line"],
                },
            },
        },
    },
    {
        "id": "t07_schedule_meeting",
        "user": "Schedule 'Architecture Sync' on 2026-12-22 for 45 minutes with bob and carol.",
        "tool": {
            "type": "function",
            "function": {
                "name": "schedule_meeting",
                "description": "Book a calendar event.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "date": {"type": "string"},
                        "duration_minutes": {"type": "integer"},
                        "attendees": {"type": "array"},
                    },
                    "required": ["title", "date", "duration_minutes", "attendees"],
                },
            },
        },
    },
    {
        "id": "t08_search_docs",
        "user": "Search documentation for 'rocBLAS tuning' returning top 3 results.",
        "tool": {
            "type": "function",
            "function": {
                "name": "search_docs",
                "description": "Full-text search over local documentation.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "top_k": {"type": "integer"},
                    },
                    "required": ["query", "top_k"],
                },
            },
        },
    },
    {
        "id": "t09_set_alarm",
        "user": "Set a repeating alarm for 06:30 labeled 'Morning run'.",
        "tool": {
            "type": "function",
            "function": {
                "name": "set_alarm",
                "description": "Configure an alarm.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "time": {"type": "string"},
                        "label": {"type": "string"},
                        "repeat": {"type": "boolean"},
                    },
                    "required": ["time", "label", "repeat"],
                },
            },
        },
    },
    {
        "id": "t10_git_commit",
        "user": "Commit staged changes with message 'fix: guard null pointer' and signoff enabled.",
        "tool": {
            "type": "function",
            "function": {
                "name": "git_commit",
                "description": "Create a git commit.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "message": {"type": "string"},
                        "signoff": {"type": "boolean"},
                    },
                    "required": ["message", "signoff"],
                },
            },
        },
    },
    {
        "id": "t11_resize_image",
        "user": "Resize /tmp/photo.png to 640x480 preserving aspect ratio.",
        "tool": {
            "type": "function",
            "function": {
                "name": "resize_image",
                "description": "Resize an image file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "width": {"type": "integer"},
                        "height": {"type": "integer"},
                        "keep_aspect": {"type": "boolean"},
                    },
                    "required": ["path", "width", "height", "keep_aspect"],
                },
            },
        },
    },
    {
        "id": "t12_http_request",
        "user": "Send a GET request to https://api.example.com/health with a 5 second timeout.",
        "tool": {
            "type": "function",
            "function": {
                "name": "http_request",
                "description": "Perform an HTTP request.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "method": {"type": "string", "enum": ["GET", "POST", "PUT", "DELETE"]},
                        "url": {"type": "string"},
                        "timeout_s": {"type": "integer"},
                    },
                    "required": ["method", "url", "timeout_s"],
                },
            },
        },
    },
    {
        "id": "t13_calc_loan",
        "user": "Calculate monthly payment for a 300000 principal at 6.25% annual rate over 30 years.",
        "tool": {
            "type": "function",
            "function": {
                "name": "calc_loan",
                "description": "Compute amortized loan payment.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "principal": {"type": "number"},
                        "annual_rate_pct": {"type": "number"},
                        "years": {"type": "integer"},
                    },
                    "required": ["principal", "annual_rate_pct", "years"],
                },
            },
        },
    },
    {
        "id": "t14_firewall_rule",
        "user": "Allow inbound TCP port 443 from 10.0.0.0/8.",
        "tool": {
            "type": "function",
            "function": {
                "name": "add_firewall_rule",
                "description": "Add a firewall rule.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["allow", "deny"]},
                        "protocol": {"type": "string", "enum": ["tcp", "udp"]},
                        "port": {"type": "integer"},
                        "cidr": {"type": "string"},
                    },
                    "required": ["action", "protocol", "port", "cidr"],
                },
            },
        },
    },
    {
        "id": "t15_dns_lookup",
        "user": "Look up AAAA records for example.org.",
        "tool": {
            "type": "function",
            "function": {
                "name": "dns_lookup",
                "description": "Resolve DNS records.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "domain": {"type": "string"},
                        "record_type": {"type": "string", "enum": ["A", "AAAA", "MX", "TXT", "CNAME"]},
                    },
                    "required": ["domain", "record_type"],
                },
            },
        },
    },
    {
        "id": "t16_archive_dir",
        "user": "Compress /var/log/app into /tmp/app.tar.zst using zstd compression.",
        "tool": {
            "type": "function",
            "function": {
                "name": "archive_dir",
                "description": "Create a compressed archive of a directory.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "source_dir": {"type": "string"},
                        "output_path": {"type": "string"},
                        "compression": {"type": "string", "enum": ["gzip", "zstd", "xz"]},
                    },
                    "required": ["source_dir", "output_path", "compression"],
                },
            },
        },
    },
    {
        "id": "t17_metric_query",
        "user": "Query average gpu_temp_c over the last 15 minutes for host turing.",
        "tool": {
            "type": "function",
            "function": {
                "name": "query_metric",
                "description": "Query a time-series metric.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "metric": {"type": "string"},
                        "host": {"type": "string"},
                        "window_minutes": {"type": "integer"},
                        "agg": {"type": "string", "enum": ["avg", "min", "max", "p95"]},
                    },
                    "required": ["metric", "host", "window_minutes", "agg"],
                },
            },
        },
    },
    {
        "id": "t18_translate",
        "user": "Translate 'System ready' from en to ja.",
        "tool": {
            "type": "function",
            "function": {
                "name": "translate_text",
                "description": "Translate text between ISO-639-1 languages.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string"},
                        "source_lang": {"type": "string"},
                        "target_lang": {"type": "string"},
                    },
                    "required": ["text", "source_lang", "target_lang"],
                },
            },
        },
    },
    {
        "id": "t19_service_ctl",
        "user": "Restart the systemd user service ustrata.service.",
        "tool": {
            "type": "function",
            "function": {
                "name": "systemd_control",
                "description": "Control a systemd unit.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "unit": {"type": "string"},
                        "action": {"type": "string", "enum": ["start", "stop", "restart", "status"]},
                        "user_scope": {"type": "boolean"},
                    },
                    "required": ["unit", "action", "user_scope"],
                },
            },
        },
    },
    {
        "id": "t20_book_flight",
        "user": "Search nonstop economy flights from SFO to NRT on 2027-01-15 for 2 passengers.",
        "tool": {
            "type": "function",
            "function": {
                "name": "search_flights",
                "description": "Search available flights.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "origin": {"type": "string"},
                        "destination": {"type": "string"},
                        "date": {"type": "string"},
                        "passengers": {"type": "integer"},
                        "nonstop": {"type": "boolean"},
                    },
                    "required": ["origin", "destination", "date", "passengers", "nonstop"],
                },
            },
        },
    },
]

# (d) Needle-in-haystack specs (4k, 8k, 16k, 32k)
NIAH_SPECS = [
    {"name": "niah_4k",  "target_tokens": 4096,  "needle": "The secret calibration code for observatory Vega-7 is 849201.", "expected": "849201"},
    {"name": "niah_8k",  "target_tokens": 8192,  "needle": "The secret calibration code for observatory Vega-7 is 371946.", "expected": "371946"},
    {"name": "niah_16k", "target_tokens": 16384, "needle": "The secret calibration code for observatory Vega-7 is 625083.", "expected": "625083"},
    {"name": "niah_32k", "target_tokens": 32768, "needle": "The secret calibration code for observatory Vega-7 is 914728.", "expected": "914728"},
]

NIAH_FILLER = [
    "The regional weather station recorded steady barometric pressure throughout the morning while coastal fog drifted across the harbor. ",
    "Archivists cataloged municipal water ledgers from the nineteenth century, noting seasonal reservoir fluctuations and canal maintenance schedules. ",
    "Botanical surveys along the northern ridge identified forty-two native fern species thriving beneath old-growth cedar canopies. ",
    "Regional rail timetables were adjusted for winter freight corridors to accommodate timber and grain shipments across the valley. ",
    "Geological core samples extracted from the basin revealed alternating strata of basalt, sandstone, and compacted river silt. ",
]
