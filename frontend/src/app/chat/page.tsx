"use client";

import { FormEvent, useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { askQuestion, ChatResponse, getMe, getToken, logout, Me } from "@/lib/api";

type Turn = { question: string; response?: ChatResponse; error?: string };

// A different look for each outcome. "Nothing found" stays deliberately neutral.
const STATUS_STYLE = {
    ok: "border-gray-200 bg-white",
    role_restricted: "border-amber-300 bg-amber-50",
    no_accessible_results: "border-gray-300 bg-gray-100",
};

const readable = (text: string) => text.replaceAll("_", " ");

// Shows **bold** from the model's answer as bold text.
function AnswerText({ text }: { text: string }) {
    return (
        <p className="whitespace-pre-wrap">
            {text.split("**").map((part, i) => (i % 2 ? <strong key={i}>{part}</strong> : part))}
        </p>
    );
}

function Badge({ children, color }: { children: string; color: string }) {
    return <span className={`rounded-full px-3 py-1 text-xs font-medium ${color}`}>{children}</span>;
}

// Who you are and what you can use, straight from GET /me.
function Header({ me, onLogout }: { me: Me; onLogout: () => void }) {
    const matters = me.matters.includes("*") ? ["All matters"] : me.matters;
    return (
        <header className="border-b border-gray-200 bg-white p-4">
            <div className="mx-auto max-w-3xl space-y-2">
                <div className="flex items-center justify-between">
                    <h1 className="text-xl font-bold">CounselBot</h1>
                    <div className="text-sm">
                        <span className="mr-3 font-medium">{me.username}</span>
                        <button onClick={onLogout} className="text-blue-600 hover:underline">
                            Switch user
                        </button>
                    </div>
                </div>
                <div className="flex flex-wrap items-center gap-2 text-xs text-gray-500">
                    Role: <Badge color="bg-blue-100 text-blue-800">{readable(me.role)}</Badge>
                    Collections:
                    {me.collections.map((c) => (
                        <Badge key={c} color="bg-green-100 text-green-800">{c}</Badge>
                    ))}
                    Matters:
                    {matters.length === 0 && <Badge color="bg-gray-100 text-gray-600">None</Badge>}
                    {matters.map((m) => (
                        <Badge key={m} color="bg-purple-100 text-purple-800">{m}</Badge>
                    ))}
                </div>
            </div>
        </header>
    );
}

// One answer: retrieval label, text and citations.
function Answer({ response }: { response: ChatResponse }) {
    return (
        <div className={`rounded-lg border p-4 ${STATUS_STYLE[response.access_status]}`}>
            <span className="mb-2 inline-block rounded bg-gray-800 px-2 py-0.5 text-xs text-white">
                {response.retrieval_type === "sql_rag" ? "SQL RAG" : "Hybrid RAG"}
            </span>
            <AnswerText text={response.answer} />
            {response.sources.length > 0 && (
                <div className="mt-3 border-t border-gray-200 pt-2 text-sm text-gray-600">
                    <p className="font-medium">Sources</p>
                    <ul className="list-disc pl-5">
                        {response.sources.map((s, i) => (
                            <li key={i}>
                                {s.source_document} — {s.section_title}
                            </li>
                        ))}
                    </ul>
                </div>
            )}
        </div>
    );
}

export default function ChatPage() {
    const router = useRouter();
    const [me, setMe] = useState<Me | null>(null);
    const [turns, setTurns] = useState<Turn[]>([]);
    const [question, setQuestion] = useState("");
    const [busy, setBusy] = useState(false);

    function signOut() {
        logout();
        window.location.replace("/");   // full reload: no chat survives
    }

    // On load: no valid token means back to the login screen.
    useEffect(() => {
        if (!getToken()) {
            router.replace("/");
            return;
        }
        getMe()
            .then(setMe)
            .catch(() => {
                logout();
                router.replace("/");
            });
    }, [router]);

    async function send(event: FormEvent) {
        event.preventDefault();
        const text = question.trim();
        if (!text || busy) return;

        setQuestion("");
        setBusy(true);
        setTurns((old) => [...old, { question: text }]);

        // Fill in the last turn with either the answer or the error.
        let result: Partial<Turn>;
        try {
            result = { response: await askQuestion(text) };
        } catch (e) {
            result = { error: e instanceof Error ? e.message : "Something went wrong." };
        }
        setTurns((old) => [...old.slice(0, -1), { question: text, ...result }]);
        setBusy(false);
    }

    if (!me) return <main className="min-h-screen bg-gray-50 p-8 text-gray-500">Loading...</main>;

    return (
        <div className="flex min-h-screen flex-col bg-gray-50 text-gray-900">
            <Header me={me} onLogout={signOut} />

            <main className="mx-auto w-full max-w-3xl flex-1 space-y-4 p-4">
                {turns.length === 0 && <p className="text-gray-500">Ask a legal question to begin.</p>}
                {turns.map((turn, i) => (
                    <div key={i} className="space-y-2">
                        <p className="ml-auto w-fit max-w-[80%] rounded-lg bg-blue-600 px-4 py-2 text-white">
                            {turn.question}
                        </p>
                        {turn.response && <Answer response={turn.response} />}
                        {turn.error && <p className="rounded bg-red-50 p-3 text-red-700">{turn.error}</p>}
                        {!turn.response && !turn.error && <p className="text-gray-500">Thinking...</p>}
                    </div>
                ))}
            </main>

            <form onSubmit={send} className="sticky bottom-0 border-t border-gray-200 bg-white p-4">
                <div className="mx-auto flex max-w-3xl gap-2">
                    <input
                        value={question}
                        onChange={(e) => setQuestion(e.target.value)}
                        placeholder="Type your question..."
                        className="flex-1 rounded-lg border border-gray-300 px-4 py-2"
                    />
                    <button
                        disabled={busy || !question.trim()}
                        className="rounded-lg bg-blue-600 px-5 py-2 text-white disabled:opacity-50"
                    >
                        Ask
                    </button>
                </div>
            </form>
        </div>
    );
}