// Wire-shape types mirroring the FastAPI Pydantic schemas this client talks
// to (src/auth/schemas.py, src/ai_tutor/api/schemas.py) — kept here rather
// than colocated with each hook since several features share them.

export type UserType = "USER" | "ADMIN";

export interface User {
  id: number;
  email: string;
  type: UserType;
  created_at: string;
}

export type AuthStatus = "loading" | "authenticated" | "unauthenticated";

export interface AuthState {
  status: AuthStatus;
  user: User | null;
}

export type MessageRole = "user" | "assistant" | "error";

export interface ChatMessage {
  role: MessageRole;
  content: string;
}

export interface ChatThreadSummary {
  thread_id: string;
  title: string;
  created_at: string;
  pinned: boolean;
}

export interface ChatThreadPage {
  threads: ChatThreadSummary[];
  has_more: boolean;
}

export interface ChatThreadDetail {
  thread_id: string;
  messages: ChatMessage[];
  has_more: boolean;
  next_before: number | null;
}

export interface Solution {
  overview: string;
  steps: string[];
  final_answer: string;
}

export type Hints = string[];

export type CircuitState = Record<string, string>;

// Admin escalation-review types — mirror ai_tutor.api.schemas'
// EscalationSummary/EscalationDetail/EscalationPage/UpdateEscalationRequest.
export type EscalationStatus = "NEW" | "IN_PROGRESS" | "QA" | "DONE" | "SKIPPED";

export interface EscalationSummary {
  id: string;
  tool_domain: string;
  source: string;
  name: string | null;
  status: EscalationStatus;
  question: string;
  created_at: string;
  promoted_at: string | null;
}

export interface EscalationDetail extends EscalationSummary {
  model_chain: string[];
  thinking_budget_tokens: number;
  reply_schema: string;
  reply_payload: Record<string, unknown>;
  thread_id: string | null;
  user_id: number | null;
  request_id: string | null;
}

export interface EscalationPage {
  items: EscalationSummary[];
  has_more: boolean;
}

export interface UpdateEscalationRequest {
  name?: string | null;
  status?: EscalationStatus | null;
}
