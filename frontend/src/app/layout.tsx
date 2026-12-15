import type { Metadata } from "next";

import "./globals.css";

export const metadata: Metadata = {
  title: "ATLAS RAG — Knowledge Workspace",
  description: "A local-first, evidence-grounded knowledge workspace.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en" dir="ltr">
      <body>{children}</body>
    </html>
  );
}
