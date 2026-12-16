"use client";

import { PointerEvent, WheelEvent, useEffect, useMemo, useRef, useState } from "react";

import {
  ArrowUpRightIcon,
  GraphIcon,
  RefreshIcon,
  ResetViewIcon,
  ZoomInIcon,
  ZoomOutIcon,
} from "@/components/ui/icons";
import type { CopyDictionary } from "@/lib/locale";
import type { Graph, GraphNode } from "@/lib/types";

type GraphViewProps = {
  t: CopyDictionary;
  graph: Graph | null;
  graphStart: string;
  onChangeGraphStart: (entityId: string) => void;
  onRefresh: () => void;
  onOpenEvidence: (evidenceId: string) => void;
};

export function GraphView({
  t,
  graph,
  graphStart,
  onChangeGraphStart,
  onRefresh,
  onOpenEvidence,
}: GraphViewProps) {
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [hoveredNodeId, setHoveredNodeId] = useState<string | null>(null);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const dragOrigin = useRef<{ x: number; y: number } | null>(null);

  useEffect(() => {
    if (!graph?.nodes.length) {
      setSelectedNodeId(null);
      return;
    }
    setSelectedNodeId((prev) =>
      prev && graph.nodes.some((n) => n.entity_id === prev)
        ? prev
        : graph.nodes[0].entity_id,
    );
  }, [graph]);

  const positions = useMemo(() => {
    const map = new Map<string, { x: number; y: number }>();
    if (!graph?.nodes.length) return map;

    const byDepth = new Map<number, GraphNode[]>();
    for (const node of graph.nodes) {
      const list = byDepth.get(node.depth) || [];
      list.push(node);
      byDepth.set(node.depth, list);
    }

    const cx = 320;
    const cy = 200;
    const sortedDepths = Array.from(byDepth.keys()).sort((a, b) => a - b);

    if (sortedDepths.length > 1 && graph.nodes.length <= 16) {
      const xPad = 110;
      const usableW = 640 - xPad * 2;
      sortedDepths.forEach((depth, depthIdx) => {
        const group = byDepth.get(depth) || [];
        const x =
          sortedDepths.length === 1
            ? cx
            : xPad + (usableW * depthIdx) / (sortedDepths.length - 1);
        group.forEach((node, index) => {
          const y = (400 / (group.length + 1)) * (index + 1);
          map.set(node.entity_id, { x, y });
        });
      });
      return map;
    }

    for (const depth of sortedDepths) {
      const group = byDepth.get(depth) || [];
      if (depth === 0 && group.length === 1) {
        map.set(group[0].entity_id, { x: cx, y: cy });
        continue;
      }
      const radius =
        sortedDepths.length === 1
          ? Math.min(150, 44 * group.length)
          : Math.min(170, 95 + depth * 55);
      group.forEach((node, index) => {
        const angle =
          (2 * Math.PI * index) / group.length - Math.PI / 2 + depth * 0.35;
        map.set(node.entity_id, {
          x: cx + radius * Math.cos(angle),
          y: cy + radius * Math.sin(angle),
        });
      });
    }
    return map;
  }, [graph]);

  const activeFocusId = hoveredNodeId || selectedNodeId;

  const connectedToFocus = useMemo(() => {
    const ids = new Set<string>();
    if (!activeFocusId || !graph) return ids;
    ids.add(activeFocusId);
    for (const edge of graph.edges) {
      if (edge.subject_entity_id === activeFocusId) ids.add(edge.object_entity_id);
      if (edge.object_entity_id === activeFocusId) ids.add(edge.subject_entity_id);
    }
    return ids;
  }, [activeFocusId, graph]);

  const selectedNode = useMemo(
    () => graph?.nodes.find((n) => n.entity_id === selectedNodeId) || null,
    [graph, selectedNodeId],
  );

  const selectedNodeEdges = useMemo(() => {
    if (!selectedNodeId || !graph) return [];
    return graph.edges.filter(
      (edge) =>
        edge.subject_entity_id === selectedNodeId ||
        edge.object_entity_id === selectedNodeId,
    );
  }, [graph, selectedNodeId]);

  function handlePointerDown(event: PointerEvent<HTMLDivElement>) {
    if ((event.target as Element).closest(".graph-node-group")) return;
    dragOrigin.current = { x: event.clientX - pan.x, y: event.clientY - pan.y };
  }

  function handlePointerMove(event: PointerEvent<HTMLDivElement>) {
    if (!dragOrigin.current) return;
    setPan({
      x: event.clientX - dragOrigin.current.x,
      y: event.clientY - dragOrigin.current.y,
    });
  }

  function handlePointerUp() {
    dragOrigin.current = null;
  }

  function handleWheel(event: WheelEvent<HTMLDivElement>) {
    event.preventDefault();
    const delta = event.deltaY < 0 ? 0.12 : -0.12;
    setZoom((current) => Math.min(2.2, Math.max(0.65, Number((current + delta).toFixed(2)))));
  }

  function resetView() {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  }

  return (
    <section className="view-page view-enter">
      <div className="view-intro">
        <div>
          <div className="welcome-kicker">
            <span className="kicker-line" />
            ELORA / {t.graph}
          </div>
          <h1>{t.graphTitle}</h1>
          <p className="intro">{t.graphHint}</p>
        </div>

        <div className="graph-controls">
          <select
            className="graph-select"
            aria-label={t.graphStartingEntity}
            value={graphStart}
            onChange={(event) => onChangeGraphStart(event.target.value)}
          >
            <option value="">{t.graphAllFirst}</option>
            {graph?.nodes.map((node) => (
              <option key={node.entity_id} value={node.entity_id}>
                {node.canonical_name} ({node.entity_type})
              </option>
            ))}
          </select>

          <button type="button" className="secondary-button" onClick={onRefresh}>
            <RefreshIcon width={14} height={14} />
            <span>{t.refresh}</span>
          </button>
        </div>
      </div>

      {graph?.nodes.length ? (
        <>
          <div className="graph-workspace">
            <div className="graph-canvas-card">
              <div className="graph-toolbar">
                <span className="empty-copy">{t.graphSelectNodeHint}</span>
                <div className="graph-zoom-controls">
                  <button
                    type="button"
                    className="icon-btn"
                    title={t.graphZoomOut}
                    aria-label={t.graphZoomOut}
                    onClick={() =>
                      setZoom((z) => Math.max(0.65, Number((z - 0.15).toFixed(2))))
                    }
                  >
                    <ZoomOutIcon width={15} height={15} />
                  </button>
                  <button
                    type="button"
                    className="icon-btn"
                    title={t.graphZoomIn}
                    aria-label={t.graphZoomIn}
                    onClick={() =>
                      setZoom((z) => Math.min(2.2, Number((z + 0.15).toFixed(2))))
                    }
                  >
                    <ZoomInIcon width={15} height={15} />
                  </button>
                  <button
                    type="button"
                    className="icon-btn"
                    title={t.graphResetView}
                    aria-label={t.graphResetView}
                    onClick={resetView}
                  >
                    <ResetViewIcon width={15} height={15} />
                  </button>
                </div>
              </div>

              <div
                className="graph-svg-wrap"
                onPointerDown={handlePointerDown}
                onPointerMove={handlePointerMove}
                onPointerUp={handlePointerUp}
                onPointerLeave={handlePointerUp}
                onWheel={handleWheel}
              >
                <svg viewBox="0 0 640 400" role="img" aria-label={t.graphTitle}>
                  <g
                    transform={`translate(${320 + pan.x} ${200 + pan.y}) scale(${zoom}) translate(-320 -200)`}
                  >
                    {graph.edges.map((edge) => {
                      const a = positions.get(edge.subject_entity_id);
                      const b = positions.get(edge.object_entity_id);
                      if (!a || !b) return null;
                      const highlighted =
                        activeFocusId &&
                        (edge.subject_entity_id === activeFocusId ||
                          edge.object_entity_id === activeFocusId);
                      const dimmed = Boolean(activeFocusId && !highlighted);
                      const mx = (a.x + b.x) / 2;
                      const my = (a.y + b.y) / 2;
                      const labelW = Math.max(54, edge.predicate.length * 7.2 + 18);
                      return (
                        <g key={edge.relationship_id}>
                          <line
                            x1={a.x}
                            y1={a.y}
                            x2={b.x}
                            y2={b.y}
                            className={`graph-edge ${
                              highlighted ? "graph-edge-highlighted" : ""
                            } ${dimmed ? "graph-edge-dimmed" : ""}`}
                          />
                          <rect
                            x={mx - labelW / 2}
                            y={my - 23}
                            width={labelW}
                            height={20}
                            rx={10}
                            className={`graph-edge-pill ${
                              dimmed ? "graph-edge-dimmed" : ""
                            }`}
                          />
                          <text
                            x={mx}
                            y={my - 9}
                            className={`graph-edge-label ${
                              dimmed ? "graph-edge-dimmed" : ""
                            }`}
                          >
                            {edge.predicate}
                          </text>
                        </g>
                      );
                    })}

                    {graph.nodes.map((node) => {
                      const point = positions.get(node.entity_id);
                      if (!point) return null;
                      const selected = selectedNodeId === node.entity_id;
                      const dimmed = Boolean(
                        activeFocusId && !connectedToFocus.has(node.entity_id),
                      );
                      const isSupplier =
                        node.entity_type.toLowerCase() === "supplier";
                      return (
                        <g
                          key={node.entity_id}
                          className={`graph-node-group ${
                            dimmed ? "graph-node-dimmed" : ""
                          }`}
                          onClick={() => setSelectedNodeId(node.entity_id)}
                          onMouseEnter={() => setHoveredNodeId(node.entity_id)}
                          onMouseLeave={() => setHoveredNodeId(null)}
                        >
                          <circle
                            cx={point.x}
                            cy={point.y}
                            r={selected ? 26 : 23}
                            className={`graph-node ${
                              isSupplier ? "graph-node-supplier" : ""
                            } ${selected ? "graph-node-selected" : ""}`}
                          />
                          <text
                            x={point.x}
                            y={point.y + 42}
                            textAnchor="middle"
                            className="graph-node-label"
                          >
                            {node.canonical_name.slice(0, 26)}
                          </text>
                          <text
                            x={point.x}
                            y={point.y + 56}
                            textAnchor="middle"
                            className="graph-node-type"
                          >
                            {node.entity_type}
                          </text>
                        </g>
                      );
                    })}
                  </g>
                </svg>
              </div>

              <div className="graph-legend">
                <span>
                  {graph.nodes.length} {t.graphEntities} · {graph.edges.length}{" "}
                  {t.graphRelationships}
                </span>
                <span>{Math.round(zoom * 100)}%</span>
                {graph.truncated && <span>{t.graphBounded}</span>}
              </div>
            </div>

            <aside className="graph-inspector">
              <div>
                <span className="section-label">{t.graphSelectedNode}</span>
                <h3>{selectedNode?.canonical_name || "—"}</h3>
              </div>

              {selectedNode && (
                <>
                  <dl className="kv-list">
                    <div>
                      <dt>{t.graphBusinessId}</dt>
                      <dd>{selectedNode.business_id || "—"}</dd>
                    </div>
                    <div>
                      <dt>{t.graphDepth}</dt>
                      <dd>{selectedNode.depth}</dd>
                    </div>
                    <div>
                      <dt>{t.graphConnections}</dt>
                      <dd>{selectedNodeEdges.length}</dd>
                    </div>
                  </dl>

                  {selectedNodeEdges.length > 0 && (
                    <div className="relationship-list">
                      {selectedNodeEdges.map((edge) => {
                        const subj = graph.nodes.find(
                          (n) => n.entity_id === edge.subject_entity_id,
                        )?.canonical_name;
                        const obj = graph.nodes.find(
                          (n) => n.entity_id === edge.object_entity_id,
                        )?.canonical_name;
                        return (
                          <div
                            key={edge.relationship_id}
                            className="relationship-card"
                          >
                            <span>{subj}</span>
                            <span className="relationship-predicate">
                              {edge.predicate}
                            </span>
                            <span>{obj}</span>
                            <div className="relationship-actions">
                              {edge.evidence_ids.map((id) => (
                                <button
                                  key={id}
                                  type="button"
                                  className="evidence-link-btn"
                                  onClick={() => onOpenEvidence(id)}
                                >
                                  <span>{t.graphOpenEvidence}</span>
                                  <ArrowUpRightIcon width={12} height={12} />
                                </button>
                              ))}
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  )}
                </>
              )}
            </aside>
          </div>

          <div className="relationship-list">
            {graph.edges.map((edge) => (
              <article className="relationship-card" key={edge.relationship_id}>
                <strong>
                  {graph.nodes.find((node) => node.entity_id === edge.subject_entity_id)
                    ?.canonical_name}
                </strong>
                <span className="relationship-predicate">{edge.predicate}</span>
                <strong>
                  {graph.nodes.find((node) => node.entity_id === edge.object_entity_id)
                    ?.canonical_name}
                </strong>
                <div className="relationship-actions">
                  {edge.evidence_ids.map((id) => (
                    <button
                      type="button"
                      key={id}
                      className="evidence-link-btn"
                      onClick={() => onOpenEvidence(id)}
                    >
                      <span>{t.graphOpenEvidence}</span>
                      <ArrowUpRightIcon width={12} height={12} />
                    </button>
                  ))}
                </div>
              </article>
            ))}
          </div>
        </>
      ) : (
        <div className="empty-state">
          <span className="empty-symbol">
            <GraphIcon width={22} height={22} />
          </span>
          <h2>{t.graphEmpty}</h2>
        </div>
      )}
    </section>
  );
}
