(function () {
  'use strict';
  if (typeof renderRoute !== 'function') return;
  if (!window.L) {
    const renderWithoutMap=renderRoute;
    renderRoute=function(result){renderWithoutMap(result);msg('route-msg','Route results are available, but the map library did not load. Check the connection and retry to view map geometry.',true)};
    return;
  }
  const routeButton=document.getElementById('route-btn');
  if(routeButton&&typeof routeButton.onclick==='function'){
    const runRoute=routeButton.onclick;
    routeButton.onclick=async function(event){routeButton.disabled=true;msg('route-msg','Calculating walking route from mapped road data…');try{await runRoute.call(this,event)}finally{routeButton.disabled=false}};
  }
  let endpointMarkers = [], routeTileLayer = null, communityFeedbackLayer = null;
  async function drawCommunityFeedback() {
    if (!routeMap || !routeMap.getBounds().isValid()) return;
    if (communityFeedbackLayer) routeMap.removeLayer(communityFeedbackLayer);
    communityFeedbackLayer=L.layerGroup().addTo(routeMap);
    try {
      const data=await api('/api/ratings/community?limit=200');
      const grouped=new Map(),bounds=routeMap.getBounds();
      for(const item of data.entries||[]){const p=item.map_point;if(!p||!bounds.contains([p.latitude,p.longitude]))continue;const key=`${p.latitude},${p.longitude}`;if(!grouped.has(key))grouped.set(key,[]);grouped.get(key).push(item)}
      for(const rows of grouped.values()){
        const item=rows[0],point=item.map_point,marker=L.circleMarker([point.latitude,point.longitude],{radius:9,color:'#8063a6',weight:3,fillColor:'#eee9f4',fillOpacity:.95}).addTo(communityFeedbackLayer);
        const content=document.createElement('div'),title=document.createElement('strong'),detail=document.createElement('p'),button=document.createElement('button');title.textContent=item.location;detail.textContent=`${rows.length} approved community submission(s); opinion only, not a verified safety rating.`;button.type='button';button.className='button secondary';button.textContent='Open feedback details';button.onclick=()=>window.dispatchEvent(new CustomEvent('safewalk:feedback-open',{detail:{id:item.id}}));content.append(title,detail,button);marker.bindPopup(content)
      }
    } catch { /* Optional map context. */ }
  }
  async function configureTiles() {
    if (!routeMap) return;
    try {
      const cfg = await api('/api/map/config');
      routeMap.eachLayer(layer => { if (layer instanceof L.TileLayer) routeMap.removeLayer(layer); });
      routeTileLayer = L.tileLayer(cfg.tile_url, {maxZoom:19, attribution:cfg.attribution}).addTo(routeMap);
      routeTileLayer.on('tileerror', () => msg('route-msg','Map tiles are unavailable right now. The route geometry and place selections remain available.',true));
    } catch (error) { msg('route-msg',`Map tile setup failed: ${error.message}. Route data may still be available.`,true); }
  }
  const drawExistingRoutes = renderRoute;
  renderRoute = function (result) {
    drawExistingRoutes(result);
    if (!routeMap) return;
    window.setTimeout(drawCommunityFeedback,0);
    configureTiles();
    requestAnimationFrame(() => routeMap && routeMap.invalidateSize({pan:false}));
    endpointMarkers.forEach(marker => routeMap.removeLayer(marker)); endpointMarkers=[];
    routeLayers=routeLayers.filter(layer=>{if(layer instanceof L.CircleMarker){routeMap.removeLayer(layer);return false}return true});
    const bounds=[];
    const facilities=new Map();
    for(const route of result.routes||result.walking_options||[]) for(const item of route.nearby_facilities||[]) {
      const id=String(item.id||`${item.latitude},${item.longitude}`);if(!facilities.has(id))facilities.set(id,item);
    }
    for (const key of ['start','destination']) {
      const place=selectedPlaces[key];
      if (!place || !Number.isFinite(Number(place.latitude)) || !Number.isFinite(Number(place.longitude))) continue;
      const latlng=[Number(place.latitude),Number(place.longitude)];
      const icon=L.divIcon({className:'',html:`<div class="map-pin ${key==='destination'?'destination':'start'}"></div>`,iconSize:[28,38],iconAnchor:[14,34]});
      const marker=L.marker(latlng,{icon}).bindPopup(`${key==='destination'?'Destination':'Starting point'}: ${esc(place.name||'Selected place')}`).addTo(routeMap);
      endpointMarkers.push(marker);bounds.push(latlng);
    }
    for(const item of facilities.values()){
      const lat=Number(item.latitude),lon=Number(item.longitude);if(!Number.isFinite(lat)||!Number.isFinite(lon))continue;
      const marker=L.circleMarker([lat,lon],{radius:7,color:'#fff',weight:2,fillColor:'#8063a6',fillOpacity:.95}).addTo(routeMap);
      const content=document.createElement('div'),title=document.createElement('strong'),details=document.createElement('p'),button=document.createElement('button');
      title.textContent=item.name||'Mapped facility';details.textContent=`${item.category||'Facility'} · Opening status unknown`;button.type='button';button.className='button secondary';button.textContent='Use as destination';
      button.onclick=()=>{setSelectedPlace('destination',{name:item.name||item.category||'Mapped facility',address:item.address||'',latitude:lat,longitude:lon,source:'mapped route facility'});showPage('travel');msg('route-msg','Route facility selected as your destination. Find routes to calculate a walking path.')};content.append(title,details,button);marker.bindPopup(content);
      routeLayers.push(marker);bounds.push([lat,lon]);
    }
    if(bounds.length){const current=routeMap.getBounds();if(current.isValid())bounds.push(current.getSouthWest(),current.getNorthEast());routeMap.fitBounds(L.latLngBounds(bounds).pad(.1),{maxZoom:16});}
  };
  if (typeof showAssistantFacilityMap === 'function') {
    const oldFacilityMap=showAssistantFacilityMap;
    showAssistantFacilityMap=function(items){oldFacilityMap(items);configureTiles();if(routeMap)requestAnimationFrame(()=>routeMap.invalidateSize({pan:false}))};
  }
  window.addEventListener('resize',()=>routeMap&&requestAnimationFrame(()=>routeMap.invalidateSize({pan:false})));
})();
