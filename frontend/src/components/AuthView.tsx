"use client";

import React, { useState } from "react";
import { CircleAlert, Eye, EyeOff } from "lucide-react";
import { useAuth } from "@/context/AuthContext";
import { ApiError } from "@/lib/api";
import Logo from "@/components/Logo";

const DEMO_ACCOUNT = {
  email: "researcher@cite.ai",
  password: "Password123!",
  name: "Demo Researcher",
};
const MIN_PASSWORD_LENGTH = 8;

const INPUT_CLASS =
  "h-11 w-full rounded-lg border border-line-strong bg-card px-3 text-base transition-colors placeholder:text-muted focus:border-ink focus:outline-none focus:ring-1 focus:ring-ink sm:text-sm";
const LABEL_CLASS = "mb-2 block text-sm font-medium";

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
    <main className="grid min-h-dvh w-full lg:grid-cols-2">
      <div className="flex flex-col px-4 py-6 sm:px-8">
        <Logo />
        <div className="m-auto w-full max-w-sm animate-rise py-10">
          <h1 className="font-serif text-[32px] leading-9 tracking-[-0.01em]">
            {isLoginMode ? "Sign in" : "Create your account"}
          </h1>
          <p className="mb-8 mt-3 text-[15px] leading-6 text-soft">
            Ask questions about your research papers and check every answer against its
            source.
          </p>

          {notice && !error && (
            <p role="status" className="mb-4 rounded-lg bg-raised p-3 text-sm text-soft">
              {notice}
            </p>
          )}
          {error && (
            <p
              role="alert"
              className="mb-4 flex items-start gap-2 rounded-lg bg-bad-soft p-3 text-sm text-bad"
            >
              <CircleAlert className="mt-0.5" aria-hidden="true" />
              <span className="min-w-0 break-words">{error}</span>
            </p>
          )}

          <form onSubmit={handleSubmit} className="space-y-4">
            {!isLoginMode && (
              <div>
                <label htmlFor="full-name" className={LABEL_CLASS}>
                  Full name <span className="font-normal text-muted">(optional)</span>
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
                  className="absolute inset-y-0 right-0 flex w-11 items-center justify-center rounded-lg text-muted transition-colors hover:text-ink"
                >
                  {showPassword ? <EyeOff /> : <Eye />}
                </button>
              </div>
              {!isLoginMode && (
                <p id="password-hint" className="mt-2 text-xs text-muted">
                  At least {MIN_PASSWORD_LENGTH} characters
                </p>
              )}
            </div>

            <button
              type="submit"
              disabled={pending !== null}
              className="h-11 w-full rounded-lg bg-ink text-sm font-medium text-page transition-colors hover:bg-soft disabled:cursor-not-allowed disabled:opacity-60"
            >
              {pending === "form"
                ? isLoginMode
                  ? "Signing in"
                  : "Creating account"
                : isLoginMode
                  ? "Sign in"
                  : "Create account"}
            </button>
          </form>

          <button
            type="button"
            onClick={handleDemo}
            disabled={pending !== null}
            className="mt-3 h-11 w-full rounded-lg border border-line-strong bg-card text-sm font-medium transition-colors hover:bg-raised disabled:cursor-not-allowed disabled:opacity-60"
          >
            {pending === "demo" ? "Opening the demo" : "Try the demo account"}
          </button>
          <p className="mt-2 text-xs leading-5 text-muted">
            The demo account is shared, so don&apos;t upload private papers to it
          </p>

          <p className="mt-8 text-sm text-soft">
            {isLoginMode ? "New to CiteRAG?" : "Already have an account?"}{" "}
            <button
              type="button"
              onClick={() => switchMode(!isLoginMode)}
              className="font-medium text-ink underline underline-offset-4"
            >
              {isLoginMode ? "Create an account" : "Sign in"}
            </button>
          </p>
        </div>
      </div>

      <ExampleAnswer />
    </main>
  );
}

/** A question, its answer and the highlighted source, using a real public paper. */
function ExampleAnswer() {
  return (
    <aside
      aria-label="Example answer"
      className="relative hidden overflow-hidden border-l border-line bg-raised lg:flex lg:flex-col lg:justify-center"
    >
      <div className="mx-auto w-full max-w-lg px-10 py-16">
        <p className="mb-2 text-xs text-muted">Example</p>
        <p className="font-serif text-2xl leading-8">
          How well did the Transformer translate English to German?
        </p>
        <p className="mt-4 text-[15px] leading-6">
          It scored 28.4 BLEU on the WMT 2014 test{" "}
          <span className="rounded-sm bg-mark px-1.5 py-0.5 font-mono text-xs font-medium">
            1
          </span>
        </p>

        <figure className="mt-10 rounded-sm bg-card px-10 pb-8 pt-10 shadow-[0_1px_2px_rgba(0,0,0,0.05),0_8px_24px_rgba(0,0,0,0.06)]">
          <figcaption className="mb-6 border-b border-line pb-4">
            <span className="block font-serif text-xl leading-7">
              Attention Is All You Need
            </span>
            <span className="mt-1 block text-xs text-muted">Vaswani et al., 2017</span>
          </figcaption>
          <blockquote className="font-serif text-[17px] leading-8">
            <span className="highlight">
              “Our model achieves 28.4 BLEU on the WMT 2014 English-to-German translation
              task”
            </span>
          </blockquote>
          <p className="mt-10 text-center font-serif text-sm text-muted">1</p>
        </figure>
      </div>
    </aside>
  );
}
