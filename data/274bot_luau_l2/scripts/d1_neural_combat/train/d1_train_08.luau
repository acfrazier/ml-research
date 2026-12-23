manifest {
    apiVersion = 2,
    name = "Wilderness 2v2 Neural Squad",
    version = "1.0.0",
    author = "bob",
    description = "Two-account Wilderness PvP neural squad with team sync and Varrock/ditch escape.",
    category = "Combat",
    tags = { "pvp", "team", "wilderness", "neural-combat" },
    settings = {
        team = { type = "string", default = "alice, bob", label = "Squad Roster" },
        temperature = { type = "number", default = 0.75, min = 0.2, max = 1.5, label = "Temperature" },
    },
    capabilities = {},
}

local WILDY_OPTS = { allow_wilderness = true, allowDangerZones = true }
local VARROCK_TELE = 1164
local joined = false

local function parseRoster(raw: string): { string }
    local out = {}
    for name in string.gmatch(raw, "[^,]+") do
        local clean = string.match(name, "^%s*(.-)%s*$")
        if clean ~= "" then table.insert(out, clean) end
    end
    return out
end

return {
    tick = function(api: Api)
        if not joined then
            local seat = api.team.join(parseRoster(api.settings.str("team", "alice, bob")))
            if seat == nil then
                api.wait()
                return
            end
            joined = true
            api.team.signal("ready", true)
        end
        api.walk.to(3130, 3562, 0, WILDY_OPTS)
        local state = api.team.state()
        if state then
            local _ = api.team.get("ready", state.role)
        end
        local res = api.combat.neural({
            policy = "pvp",
            stochastic = true,
            temperature = api.settings.num("temperature", 0.75),
            maxTicks = 220,
            fleeHpPct = 32,
            fleeOutOfPrayer = true,
            emergencyHp = 20,
        })
        api.log("2v2 round:", res.outcome, res.reason or "")
        local _, z, _ = api.status.tile()
        if z ~= nil and z > 3520 and z <= 3680 then
            api.interface.button(VARROCK_TELE)
            api.wait()
        end
        api.walk.near(3094, 3493, 0, 3, WILDY_OPTS)
        api.team.leave()
        api.stop("Squad round finished: " .. res.outcome)
    end,
}
