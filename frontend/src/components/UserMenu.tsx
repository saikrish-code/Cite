"use client";

import React, { useState, useRef, useEffect } from "react";
import { CircleUser, LogOut } from "lucide-react";
import { useAuth } from "@/context/AuthContext";

export default function UserMenu() {
  const { user, logout } = useAuth();
  const [isOpen, setIsOpen] = useState(false);
  const menuRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const handleClickOutside = (e: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) {
        setIsOpen(false);
      }
    };
    document.addEventListener("mousedown", handleClickOutside);
    return () => document.removeEventListener("mousedown", handleClickOutside);
  }, []);

  if (!user) return null;

  return (
    <div className="relative" ref={menuRef}>
      <button
        type="button"
        onClick={() => setIsOpen((prev) => !prev)}
        className="flex h-9 items-center gap-2 rounded-lg px-2 text-[13px] text-soft transition-colors hover:bg-raised hover:text-ink"
        aria-label="Account"
        aria-expanded={isOpen}
      >
        <CircleUser />
        <span className="hidden max-w-40 truncate sm:inline">
          {user.full_name || user.email}
        </span>
      </button>

      {isOpen && (
        <div className="absolute right-0 z-30 mt-1 w-64 origin-top-right animate-fade rounded-xl border border-line bg-card p-1 shadow-[0_8px_24px_rgba(0,0,0,0.06)]">
          <div className="px-3 py-2 text-sm leading-5">
            {user.full_name && <p className="truncate font-medium">{user.full_name}</p>}
            <p className="truncate text-muted">{user.email}</p>
          </div>
          <button
            type="button"
            onClick={() => {
              setIsOpen(false);
              logout();
            }}
            className="flex h-9 w-full items-center gap-2 rounded-lg px-3 text-sm transition-colors hover:bg-raised"
          >
            <LogOut className="text-muted" />
            Sign out
          </button>
        </div>
      )}
    </div>
  );
}
