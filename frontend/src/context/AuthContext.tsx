"use client";

import React, {
  createContext,
  useContext,
  useState,
  useEffect,
  useCallback,
  ReactNode,
} from "react";
import { ApiError, User, registerUser, loginUser, getCurrentUser } from "@/lib/api";

interface AuthContextType {
  user: User | null;
  token: string | null;
  isAuthenticated: boolean;
  isLoading: boolean;
  login: (email: string, password: string) => Promise<void>;
  signup: (email: string, password: string, fullName?: string) => Promise<void>;
  logout: () => void;
  /** Set when a saved session could not be checked: the backend is down. */
  connectionError: string | null;
  retryConnection: () => void;
  /** Shown on the sign-in page after a session ends on its own. */
  notice: string | null;
  expireSession: () => void;
}

const AuthContext = createContext<AuthContextType | undefined>(undefined);

const TOKEN_KEY = "citerag_access_token";
const SESSION_EXPIRED = "Your session has expired. Please sign in again.";
const RETRY_INTERVAL_MS = 4000;

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<User | null>(null);
  const [token, setToken] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [connectionError, setConnectionError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);

  // Initialize session from localStorage
  useEffect(() => {
    let active = true;
    const initAuth = async () => {
      try {
        const storedToken = localStorage.getItem(TOKEN_KEY);
        if (storedToken) {
          const profile = await getCurrentUser(storedToken);
          if (active) {
            setToken(storedToken);
            setUser(profile);
            setConnectionError(null);
          }
        }
      } catch (err) {
        const status = err instanceof ApiError ? err.status : 0;
        if (status === 401 || status === 403) {
          localStorage.removeItem(TOKEN_KEY);
          if (active) {
            setConnectionError(null);
            setNotice(SESSION_EXPIRED);
          }
        } else if (active) {
          // Keep the token: the backend may only be starting up
          setConnectionError(
            err instanceof Error ? err.message : "Could not check your session."
          );
        }
      } finally {
        if (active) {
          setIsLoading(false);
        }
      }
    };

    initAuth();
    return () => {
      active = false;
    };
  }, [attempt]);

  const retryConnection = useCallback(() => setAttempt((n) => n + 1), []);

  // Reconnect on its own once the backend is up
  useEffect(() => {
    if (!connectionError) return;
    const timer = setInterval(retryConnection, RETRY_INTERVAL_MS);
    return () => clearInterval(timer);
  }, [connectionError, retryConnection]);

  const login = useCallback(async (email: string, password: string) => {
    const authData = await loginUser(email, password);
    localStorage.setItem(TOKEN_KEY, authData.access_token);
    setToken(authData.access_token);
    setUser(authData.user);
    setNotice(null);
  }, []);

  const signup = useCallback(
    async (email: string, password: string, fullName?: string) => {
      const authData = await registerUser(email, password, fullName);
      localStorage.setItem(TOKEN_KEY, authData.access_token);
      setToken(authData.access_token);
      setUser(authData.user);
    setNotice(null);
    },
    []
  );

  const logout = useCallback(() => {
    localStorage.removeItem(TOKEN_KEY);
    setToken(null);
    setUser(null);
    setConnectionError(null);
    setNotice(null);
  }, []);

  const expireSession = useCallback(() => {
    logout();
    setNotice(SESSION_EXPIRED);
  }, [logout]);

  return (
    <AuthContext.Provider
      value={{
        user,
        token,
        isAuthenticated: !!user && !!token,
        isLoading,
        login,
        signup,
        logout,
        connectionError,
        retryConnection,
        notice,
        expireSession,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth(): AuthContextType {
  const context = useContext(AuthContext);
  if (!context) {
    throw new Error("useAuth must be used within an AuthProvider");
  }
  return context;
}
