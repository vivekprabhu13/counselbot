// One place for every call to the FastAPI backend.
const API_URL = "http://127.0.0.1:8000";
const TOKEN_KEY = "counselbot_token";

export type Me = {
    username: string;
    role: string;
    collections: string[];
    matters: string[];
};

// The token lives in sessionStorage: it is cleared when the tab is closed.
export const getToken = () => sessionStorage.getItem(TOKEN_KEY);
export const logout = () => sessionStorage.removeItem(TOKEN_KEY);

// Shared fetch: adds the token and turns error responses into Error objects.
async function request<T>(path: string, body?: object): Promise<T> {
    const token = getToken();
    const response = await fetch(`${API_URL}${path}`, {
        method: body ? "POST" : "GET",
        headers: {
            "Content-Type": "application/json",
            ...(token ? { Authorization: `Bearer ${token}` } : {}),
        },
        body: body ? JSON.stringify(body) : undefined,
    });
    if (!response.ok) {
        const error = await response.json().catch(() => null);
        throw new Error(error?.detail ?? "Something went wrong. Please try again.");
    }
    return response.json();
}

export async function login(username: string, password: string) {
    logout();
    const data = await request<{ access_token: string }>("/login", { username, password });
    sessionStorage.setItem(TOKEN_KEY, data.access_token);
}

export const getMe = () => request<Me>("/me");

export type Source = {
    source_document: string;
    section_title: string;
    collection: string;
};

export type ChatResponse = {
    answer: string;
    sources: Source[];
    retrieval_type: "hybrid_rag" | "sql_rag";
    role: string;
    access_status: "ok" | "role_restricted" | "no_accessible_results";
};

// Only the question is sent. Role and matters come from the token.
export const askQuestion = (question: string) => request<ChatResponse>("/chat", { question });