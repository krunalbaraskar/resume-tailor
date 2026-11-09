"use client";

import { createContext, ReactNode, useCallback, useContext, useEffect, useRef, useState } from "react";

import { IconCheckCircle, IconX } from "./icons";

type ToastApi = { show: (message: string) => void };
const ToastContext = createContext<ToastApi>({ show: () => {} });

export const useToast = () => useContext(ToastContext);

const VISIBLE_MS = 4500;

/** A dark confirmation pill in the top-right corner (e.g. "Job description saved"). */
export function ToastProvider({ children }: { children: ReactNode }) {
  const [message, setMessage] = useState<string | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);

  const dismiss = useCallback(() => {
    if (timer.current) clearTimeout(timer.current);
    setMessage(null);
  }, []);

  const show = useCallback((text: string) => {
    if (timer.current) clearTimeout(timer.current);
    setMessage(text);
    timer.current = setTimeout(() => setMessage(null), VISIBLE_MS);
  }, []);

  useEffect(() => () => {
    if (timer.current) clearTimeout(timer.current);
  }, []);

  return (
    <ToastContext.Provider value={{ show }}>
      {children}
      {message && (
        <div className="toast" role="status">
          <IconCheckCircle size={20} />
          <span>{message}</span>
          <button className="toast-close" onClick={dismiss} aria-label="Dismiss">
            <IconX size={16} />
          </button>
        </div>
      )}
    </ToastContext.Provider>
  );
}
