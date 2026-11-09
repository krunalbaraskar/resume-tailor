"use client";

import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";

import { clearToken, getToken } from "./api";

/** Use at the top of any page that needs a login. Returns true once we know there is a
 *  token; otherwise it sends the visitor to /login. (The API still checks every request.) */
export function useRequireAuth(): boolean {
  const router = useRouter();
  const [ready, setReady] = useState(false);
  useEffect(() => {
    if (getToken()) setReady(true);
    else router.replace("/login");
  }, [router]);
  return ready;
}

export function useLogout(): () => void {
  const router = useRouter();
  return () => {
    clearToken();
    router.replace("/login");
  };
}
