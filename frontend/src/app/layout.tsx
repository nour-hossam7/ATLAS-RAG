import type { Metadata } from "next";

import "./globals.css";

export const metadata: Metadata = {
  title: "ELORA — Knowledge Workspace",
  description:
    "Your Knowledge. One Intelligence. Connect knowledge. Discover answers. Think deeper.",
};

export default function RootLayout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en" dir="ltr">
      <body>{children}</body>
    </html>
  );
}
