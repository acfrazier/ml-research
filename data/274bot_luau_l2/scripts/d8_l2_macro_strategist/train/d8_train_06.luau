manifest {
    apiVersion = 2,
    name = "Wilderness PvP Squad Coordinator",
    version = "1.0.0",
    author = "pvp-ops",
    description = "Coordinates a 4-account Wilderness PvP squad across restock, rally, neural fight, and escape.",
    category = "Strategist",
    tags = { "l2", "pvp", "team", "neural-combat", "wilderness" },
    settings = {
        team = { type = "string", default = "alice,bob,carol,dave", label = "Squad roster (CSV)" },
        minSharks = { type = "number", default = 8, min = 2, max = 20, label = "Minimum Sharks" },
    },
    capabilities = {},
}

local phase = "JOIN"
local roleNum = 0
local activeMembers = 0
local teamPhase = "none"

local function parseRoster(csv: string): { string }
    local out = {}
    for s in string.gmatch(csv, "[^,]+") do
        local t = string.match(s, "^%s*(.-)%s*$")
        if t ~= nil and t ~= "" then table.insert(out, t) end
    end
    return out
end

return {
    tick = function(api: Api)
        local roster = parseRoster(api.settings.str("team", "alice,bob,carol,dave"))
        local seat = api.team.join(roster)
        if seat ~= nil then roleNum = seat.role end

        local st = api.team.state()
        if st ~= nil then
            roleNum = st.role
            activeMembers = 0
            for _, m in ipairs(st.members) do
                if m.state == "active" then activeMembers += 1 end
            end
        end

        phase = "RESTOCK"
        local need = math.max(0, api.settings.num("minSharks", 8) - api.inventory.count("Shark"))
        if need > 0 then
            api.team.signal("stage", "restocking", { scope = "member" })
            local acq = api.acquire("Shark", need, { method = "bank" })
            if not acq.ok then api.stop("Squad restock failed") end
        end

        phase = "RALLY"
        api.team.signal("stage", "ready", { scope = "member" })
        if st ~= nil and st.isLeader then
            api.team.signal("phase", "engage", { scope = "team", latch = true })
        end
        local tp = api.team.get("phase", "team")
        teamPhase = if type(tp) == "string" then tp else "wait"

        local rally = api.walk.near(3224, 3218, 0, 3, { allow_wilderness = true })
        if not rally.ok then api.stop("Rally walk aborted") end

        phase = "ENGAGE"
        local res = api.combat.neural({
            policy = "pvp",
            stochastic = true,
            temperature = 1.0,
            maxTicks = 300,
            fleeHpPct = 40,
            fleeOutOfPrayer = true,
            emergencyHp = 28,
        })
        if res.outcome == "flee" then
            phase = "DITCH_ESCAPE"
            api.team.signal("stage", "escaping", { scope = "member" })
            api.walk.near(3222, 3218, 0, 2, { allow_wilderness = true })
            api.stop("Escaped to ditch: " .. (res.reason or "ripcord"))
        end
        phase = "EXTRACT"
        api.stop("PvP engagement ended: " .. res.outcome)
    end,
    onPaint = function(ctx: PaintContext)
        ctx.fillStyle = "rgba(35, 10, 14, 0.9)"
        ctx:fillRect(10, 10, 270, 78)
        ctx.font = "12px sans-serif"
        ctx.fillStyle = "#f87171"
        ctx:fillText("Wildy PvP Squad [" .. phase .. "]", 18, 28)
        ctx.font = "11px monospace"
        ctx.fillStyle = "#f1f5f9"
        ctx:fillText(string.format("Role:%d | Active:%d | Team:%s", roleNum, activeMembers, teamPhase), 18, 52)
    end,
    onStop = function(reason: string)
        api.log("PvP Squad stopped:", reason, "role=" .. tostring(roleNum), "phase=" .. phase)
    end,
}
