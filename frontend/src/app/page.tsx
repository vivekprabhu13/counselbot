"use client";

import { useState } from "react";
import { login } from "@/lib/api";

// Demo accounts for one-click login. These are labels only: the real role and
// matters always come from the backend token.
const DEMO_USERS = [
  { username: "gc.sharma", label: "General Counsel" },
  { username: "adv.rao", label: "Corporate Counsel" },
  { username: "adv.nair", label: "Corporate Counsel" },
  { username: "adv.khan", label: "Litigation Counsel" },
  { username: "adv.iyer", label: "Litigation Counsel" },
  { username: "comp.deshpande", label: "Compliance Officer" },
  { username: "comp.bose", label: "Compliance Officer" },
  { username: "para.sneha", label: "Paralegal" },
];
const DEMO_PASSWORD = "demo@123";

export default function LoginPage() {

  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  async function signIn(username: string) {
    setBusy(true);
    setError("");
    try {
      await login(username, DEMO_PASSWORD);
      window.location.assign("/chat");   // every login starts a fresh chat
    } catch (e) {
      setError(e instanceof Error ? e.message : "Login failed.");
    } finally {
      setBusy(false);   // always re-enable, after success or failure
    }
  }

  return (
    <main className="min-h-screen bg-gray-50 p-8 text-gray-900">
      <div className="mx-auto max-w-xl">
        <h1 className="text-3xl font-bold">CounselBot</h1>
        <p className="mb-6 text-gray-600">Choose a demo account to sign in.</p>

        {error && <p className="mb-4 rounded bg-red-50 p-3 text-red-700">{error}</p>}

        <div className="grid grid-cols-2 gap-3">
          {DEMO_USERS.map((user) => (
            <button
              key={user.username}
              onClick={() => signIn(user.username)}
              disabled={busy}
              className="rounded-lg border border-gray-200 bg-white p-4 text-left hover:border-blue-500 disabled:opacity-50"
            >
              <span className="block font-semibold">{user.username}</span>
              <span className="text-sm text-gray-600">{user.label}</span>
            </button>
          ))}
        </div>
      </div>
    </main>
  );
}