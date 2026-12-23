manifest {
    apiVersion = 2,
    name = "Edgeville 4v4 Neural Squad",
    version = "1.0.0",
    author = "carol",
    description = "Four-account Wilderness hybrid PvP squad with bank restock, team sync, and clean lead handoff.",
    category = "Combat",
    tags = { "pvp", "team", "wilderness", "neural-combat" },
    settings = {
        team = { type = "string", default = "alice, bob, carol, dave", label = "Team" },
        temperature = { type = "number", default = 0.9, min = 0.3, max = 1.6, label = "Temperature" },
    },
    capabilities = {},
}

local WILDY_OPTS = { allow_wilderness = true, allowDangerZones = true }
local role = 0

local function splitCsv(s: string): { string }
    local t = {}
    for part in string.gmatch(s, "[^,]+") do
        local w = string.match(part, "^%s*(.-)%s*$")
        if w ~= "" then table.insert(t, w) end
    end
    return t
end

local function leaveSquad(api: Api)
    local st = api.team.state()
    if st and st.isLeader then api.team.lead() end
    api.team.leave()
end

return {
    tick = function(api: Api)
        if role == 0 then
            local rawTeam = api.settings.str("team", "alice, bob, carol, dave")
            if rawTeam == "" then rawTeam = "alice, bob, carol, dave" end
            local seat = api.team.join(splitCsv(rawTeam))
            if seat == nil then api.wait(); return end
            role = seat.role
        end
        if api.bank.openNearest().status == "done" then
            api.bank.withdraw("Shark", "Withdraw-5")
            api.bank.withdraw("Cooked karambwan", "Withdraw-5")
            api.bank.close()
        end
        api.equipment.wear("Rune scimitar")
        api.walk.to(3124 + role * 2, 3558, 0, WILDY_OPTS)
        api.team.signal("engage", { role = role, ready = true }, { scope = "member" })
        local _ = api.team.get("engage", role)
        local res = api.combat.neural({
            policy = "pvp",
            stochastic = true,
            temperature = api.settings.num("temperature", 0.9),
            maxTicks = 200,
            fleeHpPct = 30,
            fleeOutOfPrayer = true,
            emergencyHp = 20,
        })
        api.log("4v4 squad outcome:", res.outcome, res.reason or "")
        local _, z, _ = api.status.tile()
        if z ~= nil and z > 3520 then
            api.walk.near(3094, 3493, 0, 3, WILDY_OPTS)
        end
        api.interface.button(5621)
        leaveSquad(api)
        api.stop("Squad session complete")
    end,
}
