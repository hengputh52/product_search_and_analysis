export interface ProductResult {
  rank?: number | null
  score?: number | null
  product_id: string
  title?: string | null
  brand?: string | null
  category?: string | null
  price?: number | null
  rating?: number | null
  source?: string | null
  source_url?: string | null
  image_url?: string | null
  description?: string | null
  features?: string[] | null
  specs?: Record<string, unknown> | null
}

export interface SearchResponse {
  query: string
  method: string
  total: number
  latency_ms: number
  results: ProductResult[]
}

export interface CompareMethodRun {
  method: string
  latency_ms: number
  results: ProductResult[]
}

export interface CompareResponse {
  query: string
  top_k: number
  methods: string[]
  runs: Record<string, CompareMethodRun>
  overlap_matrix: Record<string, Record<string, number>>
  total_latency_ms: number
}

export interface ConversationSummary {
  id: string
  title: string
  method: string
  message_count: number
  last_message_preview?: string | null
  created_at: string
  updated_at: string
}

export interface ConversationMessage {
  id: string
  role: 'user' | 'assistant'
  content: string
  retrieved_products?: ProductResult[] | null
  method?: string | null
  grounded?: boolean | null
  verification_status?: 'verified' | 'unverified' | 'warning' | 'refused' | string | null
  verification_warnings?: string[]
  scope_reason?: string | null
  used_fallback?: boolean
  latency_ms?: number | null
  created_at: string
}

export interface ConversationDetail {
  id: string
  title: string
  method: string
  message_count: number
  created_at: string
  updated_at: string
  messages: ConversationMessage[]
}

export interface ChatTimings {
  retrieval_ms?: number
  first_token_ms?: number
  total_ms?: number
}

export interface ChatMessage {
  id: string
  role: 'user' | 'assistant'
  content: string
  retrieved_products?: ProductResult[]
  method?: string
  grounded?: boolean
  verification_status?: 'verified' | 'unverified' | 'warning' | 'refused' | string
  verification_warnings?: string[]
  cited_indices?: number[]
  scope_reason?: string
  used_fallback?: boolean
  fallback_reason?: string | null
  llm_provider?: string
  llm_model?: string
  timings?: ChatTimings
  latency_ms?: number | null
  isStreaming?: boolean
  error?: string
  created_at: string
}

export interface HealthResponse {
  status: string
  index_loaded: boolean
  total_products: number
  unique_terms: number
  dense_ready: boolean
  dense_loading: boolean
  link_graph_ready: boolean
  available_methods: string[]
  default_method: string
  llm_provider: string
  llm_model: string
  llm_configured: boolean
}

export interface DistributionItem {
  name: string
  count: number
  share: number
}

export interface TopPageRankProduct {
  rank: number
  product_id: string
  title: string
  brand?: string | null
  category?: string | null
  price?: number | null
  source?: string | null
  pagerank: number
}

export interface BenchmarkReportMeta {
  filename: string
  timestamp: string
  top_k: number
  n_queries: number
  methods: string[]
  has_cutoffs: boolean
}

export interface PairwiseSignificance {
  method_a: string
  method_b: string
  metric: string
  mean_delta: number
  wins: number
  ties: number
  losses: number
  paired_t_p: number
  wilcoxon_p: number
}

export interface PerQueryScore {
  query: string
  group: string
  scores: Record<string, number>
}

export interface RecentQueryLog {
  query: string
  endpoint: string
  method: string
  result_count: number
  latency_ms: number
  created_at: string
}

export interface AnalyticsResponse {
  index: {
    total_products: number
    unique_terms: number
    total_postings: number
    total_tokens: number
    avg_doc_length: number
    index_size_mb: number
    price_coverage: number
    rating_coverage: number
    avg_price: number | null
    median_price: number | null
    source_count: number
    category_count: number
    sources: DistributionItem[]
    top_categories: DistributionItem[]
  }
  embeddings: {
    ready: boolean
    loading: boolean
    model_name: string
    vector_count: number
    dimensions: number
    size_mb: number
  }
  link_graph: {
    ready: boolean
    damping?: number | null
    top_k?: number | null
    min_sim?: number | null
    catalog_nodes: number
    catalog_edges: number
    avg_out_degree: number
    notebookcheck_nodes: number
    notebookcheck_edges: number
    size_mb: number
    top_pagerank_products: TopPageRankProduct[]
  }
  methods: {
    available: string[]
    default: string
  }
  benchmark: {
    available: boolean
    selected_report: string | null
    timestamp?: string
    available_reports: BenchmarkReportMeta[]
    top_k: number
    n_queries: number
    methods: string[]
    best_method: string | null
    summary: Record<string, Record<string, number>>
    by_group: Record<string, Record<string, Record<string, number>>>
    cutoffs: Record<string, Record<string, Record<string, number>>>
    pairwise_significance: PairwiseSignificance[]
    per_query: PerQueryScore[]
  }
  telemetry: {
    total_queries: number
    queries_last_24h: number
    avg_latency_ms: number
    p50_latency_ms: number
    p95_latency_ms: number
    avg_results: number
    zero_result_rate: number
    method_distribution: Record<string, number>
    endpoint_distribution: Record<string, number>
    recent_queries: RecentQueryLog[]
  }
}
