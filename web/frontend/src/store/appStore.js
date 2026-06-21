import { create } from 'zustand';
import dayjs from 'dayjs';

const useAppStore = create((set) => ({
  // Current selected datetime (15-min aligned)
  currentDatetime: '2019-06-15T08:00:00',
  setCurrentDatetime: (dt) => set({ currentDatetime: dt }),

  // Selected zone (1–263, null = none selected)
  selectedZone: null,
  setSelectedZone: (zoneId) => set({ selectedZone: zoneId }),

  // Horizon to display on heatmap (0=15min, 1=30min, 2=45min)
  horizonIndex: 0,
  setHorizonIndex: (idx) => set({ horizonIndex: idx }),

  // Animation playing
  isPlaying: false,
  setIsPlaying: (v) => set({ isPlaying: v }),

  // Demand color scale max (auto or manual)
  demandColorMax: 300,
  setDemandColorMax: (v) => set({ demandColorMax: v }),

  // Advance datetime by 15 min
  advanceDatetime: () => set((state) => ({
    currentDatetime: dayjs(state.currentDatetime).add(15, 'minute').format('YYYY-MM-DDTHH:mm:ss'),
  })),
}));

export default useAppStore;
