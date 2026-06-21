/**
 * DemandHeatmap.jsx
 * deck.gl GeoJsonLayer rendering NYC taxi zone polygons colored by predicted demand.
 * Clicking a zone selects it for detail view.
 */
import { useState, useCallback } from 'react';
import DeckGL from '@deck.gl/react';
import { GeoJsonLayer } from '@deck.gl/layers';
import Map from 'react-map-gl/maplibre';
import useAppStore from '../../store/appStore';

const NYC_INITIAL_VIEW = {
  longitude: -73.98,
  latitude:  40.73,
  zoom:      10.5,
  pitch:     0,
  bearing:   0,
};

// Demand → RGB color (white → yellow → orange → red)
function demandToColor(demand, maxDemand = 300) {
  const t = Math.min(demand / maxDemand, 1.0);
  if (t < 0.33) {
    const s = t / 0.33;
    return [255, Math.round(255 * (1 - s * 0.5)), Math.round(255 * (1 - s)), 180];
  } else if (t < 0.66) {
    const s = (t - 0.33) / 0.33;
    return [255, Math.round(255 * (0.5 - s * 0.3)), 0, 200];
  } else {
    const s = (t - 0.66) / 0.34;
    return [Math.round(255 * (1 - s * 0.4)), 0, 0, 220];
  }
}

export default function DemandHeatmap({ geojsonData }) {
  const { selectedZone, setSelectedZone, horizonIndex, demandColorMax } = useAppStore();
  const [hoverInfo, setHoverInfo] = useState(null);

  const demandKey = ['demand_t1', 'demand_t2', 'demand_t3'][horizonIndex];

  const layers = geojsonData ? [
    new GeoJsonLayer({
      id: 'demand-zones',
      data: geojsonData,
      pickable: true,
      stroked: true,
      filled: true,
      lineWidthMinPixels: 0.5,
      getFillColor: (f) => {
        const demand = f.properties?.[demandKey] ?? 0;
        return demandToColor(demand, demandColorMax);
      },
      getLineColor: (f) => {
        const isSelected = f.properties?.LocationID === selectedZone;
        return isSelected ? [255, 255, 255, 255] : [100, 100, 100, 80];
      },
      getLineWidth: (f) => f.properties?.LocationID === selectedZone ? 2 : 0.5,
      onClick: ({ object }) => {
        if (object) setSelectedZone(object.properties?.LocationID ?? null);
      },
      onHover: (info) => setHoverInfo(info.object ? info : null),
      updateTriggers: {
        getFillColor: [demandKey, demandColorMax],
        getLineColor: [selectedZone],
      },
    }),
  ] : [];

  return (
    <div style={{ position: 'relative', width: '100%', height: '100%' }}>
      <DeckGL
        initialViewState={NYC_INITIAL_VIEW}
        controller
        layers={layers}
      >
        <Map
          mapStyle="https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json"
          attributionControl={false}
        />
      </DeckGL>

      {/* Tooltip */}
      {hoverInfo && (
        <div style={{
          position: 'absolute',
          left: hoverInfo.x + 12,
          top:  hoverInfo.y + 12,
          background: 'rgba(20,20,30,0.92)',
          color: '#fff',
          padding: '8px 12px',
          borderRadius: 6,
          fontSize: 13,
          pointerEvents: 'none',
          zIndex: 10,
        }}>
          <div><b>Zone {hoverInfo.object?.properties?.LocationID}</b></div>
          <div>{hoverInfo.object?.properties?.zone}</div>
          <div>Demand: <b>{hoverInfo.object?.properties?.[demandKey] ?? '—'}</b> trips</div>
        </div>
      )}

      {/* Color scale legend */}
      <div style={{
        position: 'absolute', bottom: 32, left: 16,
        background: 'rgba(20,20,30,0.85)', color: '#fff',
        padding: '8px 12px', borderRadius: 6, fontSize: 12,
      }}>
        <div style={{ marginBottom: 4 }}>Predicted Demand (trips/15min)</div>
        <div style={{ display: 'flex', gap: 2 }}>
          {[0, 0.2, 0.4, 0.6, 0.8, 1.0].map((t) => {
            const [r, g, b] = demandToColor(t * demandColorMax, demandColorMax);
            return (
              <div key={t} style={{ width: 24, height: 14, background: `rgb(${r},${g},${b})` }} />
            );
          })}
        </div>
        <div style={{ display: 'flex', justifyContent: 'space-between', marginTop: 2 }}>
          <span>0</span><span>{demandColorMax}+</span>
        </div>
      </div>
    </div>
  );
}
