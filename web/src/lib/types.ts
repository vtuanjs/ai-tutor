// Wire-shape types mirroring the FastAPI Pydantic schemas this client talks
// to (src/auth/schemas.py, src/ai_tutor/api/schemas.py) — kept here rather
// than colocated with each hook since several features share them.

export interface User {
  id: number;
  email: string;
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
