"use client";

import React, { useState } from "react";
import { AlertCircle, BookOpen, Eye, EyeOff } from "lucide-react";
import { useAuth } from "@/context/AuthContext";
import { ApiError } from "@/lib/api";

const DEMO_ACCOUNT = {
  email: "researcher@cite.ai",
  password: "Password123!",
  name: "Demo Researcher",
};
const MIN_PASSWORD_LENGTH = 8;

const INPUT_CLASS =
  "w-full h-11 bg-slate-950 border border-slate-700 rounded-lg px-3 text-base sm:text-sm text-slate-100 placeholder:text-slate-500 focus:outline-hidden focus:border-indigo-400 focus:ring-2 focus:ring-indigo-500/40";
const LABEL_CLASS = "block text-sm font-medium text-slate-200 mb-1.5";

export default function AuthView() {
  const { login, signup, notice } = useAuth();
  const [isLoginMode, setIsLoginMode] = useState(true);
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [fullName, setFullName] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [pending, setPending] = useState<"form" | "demo" | null>(null);

  const switchMode = (loginMode: boolean) => {
    setIsLoginMode(loginMode);
    setError(null);
  };

  /** Run a sign-in action. On success this view unmounts. */
  const run = async (kind: "form" | "demo", action: () => Promise<void>) => {
    setError(null);
    setPending(kind);
    try {
      await action();
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Something went wrong. Try again.");
    } finally {
      setPending(null);
    }
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (pending) return;

    if (!isLoginMode && password.length < MIN_PASSWORD_LENGTH) {
      setError(`Password must be at least ${MIN_PASSWORD_LENGTH} characters long.`);
      return;
    }
    run("form", () =>
      isLoginMode
        ? login(email.trim(), password)
        : signup(email.trim(), password, fullName.trim() || undefined)
    );
  };

  const handleDemo = () =>
    run("demo", async () => {
      try {
        await login(DEMO_ACCOUNT.email, DEMO_ACCOUNT.password);
      } catch (err) {
        // Create the demo account only if it is missing, not when the backend is down
        if (!(err instanceof ApiError) || err.status !== 401) throw err;
        await signup(DEMO_ACCOUNT.email, DEMO_ACCOUNT.password, DEMO_ACCOUNT.name);
      }
    });

  return (
    <main className="min-h-dvh w-full flex items-center justify-center px-4 py-8 bg-slate-950">
      <div className="w-full max-w-sm">
        <div className="flex items-center gap-2.5 mb-8">
          <div className="h-9 w-9 rounded-lg bg-indigo-600 flex items-center justify-center text-white">
            <BookOpen className="h-5 w-5" aria-hidden="true" />
          </div>
          <span className="text-lg font-semibold text-slate-100">CiteRAG</span>
        </div>

        <h1 className="text-2xl font-semibold tracking-tight text-slate-50">
          {isLoginMode ? "Sign in" : "Create your account"}
        </h1>
        <p className="mt-2 mb-6 text-sm text-slate-400">
          Ask questions about your research papers and check every answer against its
          source.
        </p>

        {notice && !error && (
          <p
            role="status"
            className="mb-4 p-3 rounded-lg bg-amber-950/50 border border-amber-800/60 text-sm text-amber-200"
          >
            {notice}
          </p>
        )}
        {error && (
          <div
            role="alert"
            className="mb-4 p-3 rounded-lg bg-red-950/60 border border-red-800/60 text-sm text-red-200 flex items-start gap-2"
          >
            <AlertCircle className="h-4 w-4 text-red-400 shrink-0 mt-0.5" aria-hidden="true" />
            <span className="min-w-0 break-words">{error}</span>
          </div>
        )}

        <form onSubmit={handleSubmit} className="space-y-4">
          {!isLoginMode && (
            <div>
              <label htmlFor="full-name" className={LABEL_CLASS}>
                Full name <span className="font-normal text-slate-400">(optional)</span>
              </label>
              <input
                id="full-name"
                name="name"
                type="text"
                autoComplete="name"
                maxLength={128}
                value={fullName}
                onChange={(e) => setFullName(e.target.value)}
                className={INPUT_CLASS}
              />
            </div>
          )}

          <div>
            <label htmlFor="email" className={LABEL_CLASS}>
              Email
            </label>
            <input
              id="email"
              name="email"
              type="email"
              autoComplete="email"
              required
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="name@university.edu"
              className={INPUT_CLASS}
            />
          </div>

          <div>
            <label htmlFor="password" className={LABEL_CLASS}>
              Password
            </label>
            <div className="relative">
              <input
                id="password"
                name="password"
                type={showPassword ? "text" : "password"}
                autoComplete={isLoginMode ? "current-password" : "new-password"}
                required
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                aria-describedby={isLoginMode ? undefined : "password-hint"}
                className={`${INPUT_CLASS} pr-11`}
              />
              <button
                type="button"
                onClick={() => setShowPassword((shown) => !shown)}
                aria-label={showPassword ? "Hide password" : "Show password"}
                className="absolute inset-y-0 right-0 w-11 flex items-center justify-center rounded-r-lg text-slate-400 hover:text-slate-200 focus-visible:outline-2 focus-visible:outline-indigo-400"
              >
                {showPassword ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
              </button>
            </div>
            {!isLoginMode && (
              <p id="password-hint" className="mt-1.5 text-xs text-slate-400">
                At least {MIN_PASSWORD_LENGTH} characters.
              </p>
            )}
          </div>

          <button
            type="submit"
            disabled={pending !== null}
            className="w-full h-11 rounded-lg bg-indigo-600 hover:bg-indigo-500 disabled:opacity-60 disabled:cursor-not-allowed text-white text-sm font-semibold transition-colors cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-indigo-400"
          >
            {pending === "form"
              ? isLoginMode
                ? "Signing in..."
                : "Creating account..."
              : isLoginMode
                ? "Sign in"
                : "Create account"}
          </button>
        </form>

        <button
          type="button"
          onClick={handleDemo}
          disabled={pending !== null}
          className="mt-3 w-full h-11 rounded-lg border border-slate-700 hover:bg-slate-900 disabled:opacity-60 disabled:cursor-not-allowed text-sm font-medium text-slate-200 transition-colors cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-indigo-400"
        >
          {pending === "demo" ? "Opening demo..." : "Try the demo account"}
        </button>
        <p className="mt-2 text-xs text-slate-400">
          The demo account is shared, so don&apos;t upload private papers to it.
        </p>

        <p className="mt-8 text-sm text-slate-400">
          {isLoginMode ? "New to CiteRAG?" : "Already have an account?"}{" "}
          <button
            type="button"
            onClick={() => switchMode(!isLoginMode)}
            className="font-medium text-indigo-300 hover:text-indigo-200 underline underline-offset-4 cursor-pointer"
          >
            {isLoginMode ? "Create an account" : "Sign in"}
          </button>
        </p>
      </div>
    </main>
  );
}
