(function (root) {
  const FACILITY_LABELS = Object.freeze({
    hospital: 'Hospital',
    clinic: 'Clinic',
    doctors: "Doctor's office",
    pharmacy: 'Pharmacy',
    police: 'Police station',
    public_toilet: 'Public toilet',
    restaurant: 'Restaurant',
    cafe: 'Cafe',
    waiting_place: 'Bench / waiting place',
    metro: 'Metro station',
    bus: 'Bus stop',
    rail_station: 'Railway station',
    public_transport: 'Public transport'
  });

  function validPoint(point) {
    return Boolean(point && point.latitude !== null && point.latitude !== undefined && point.latitude !== '' &&
      point.longitude !== null && point.longitude !== undefined && point.longitude !== '' &&
      Number.isFinite(Number(point.latitude)) && Number.isFinite(Number(point.longitude)) &&
      Number(point.latitude) >= -90 && Number(point.latitude) <= 90 &&
      Number(point.longitude) >= -180 && Number(point.longitude) <= 180);
  }

  function resolveNearbyLocation({ selected, current, savedManual } = {}) {
    for (const [point, source] of [[selected, 'selected'], [current, 'current'], [savedManual, 'saved manual']]) {
      if (validPoint(point)) return { latitude: Number(point.latitude), longitude: Number(point.longitude), source };
    }
    return null;
  }

  function facilityLabel(category) {
    return FACILITY_LABELS[category] || 'Facility';
  }

  function addressLabel(address) {
    const value = typeof address === 'string' ? address.trim() : '';
    return value || null;
  }

  const api = { FACILITY_LABELS, addressLabel, facilityLabel, resolveNearbyLocation, validPoint };
  root.SafeWalkNearbyPlaces = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof globalThis !== 'undefined' ? globalThis : window);
