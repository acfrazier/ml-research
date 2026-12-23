--!nonstrict
manifest {
    apiVersion = 2,
    name = "Duo Readiness Beacon",
    version = "1.0.0",
    author = "274bot",
    description = "Joins a two-account roster, publishes member readiness, checks signals, and leaves cleanly.",
    category = "Team",
    tags = { "team", "duo", "signals" },
    settings = {
        roster = {
            type = "string",
            default = "alice, bob",
            label = "Duo roster",
        },
    },
    capabilities = {},
}

local function parseRoster(raw: string): { string }
    local names = {}
    for token in string.gmatch(raw, "[^,]+") do
        local trimmed = string.match(token, "^%s*(.-)%s*$")
        if trimmed and trimmed ~= "" then
            table.insert(names, trimmed)
        end
    end
    return names
end

return {
    tick = function(api: Api)
        local roster = parseRoster(api.settings.str("roster", "alice, bob"))
        local seat = api.team.join(roster)
        if not seat then
            api.wait()
            return
        end

        api.team.signal("stage", "ready", { scope = "member" })
        api.wait()

        local st = api.team.state()
        if not st then
            api.stop("team state unavailable")
        end

        local ownStage = api.team.get("stage")
        local leadStage = api.team.get("stage", 1)
        api.log("role=" .. tostring(st.role) .. "/" .. tostring(st.size), "own=" .. tostring(ownStage), "r1=" .. tostring(leadStage))

        api.team.signal("stage", nil)
        api.wait()
        api.stop("duo roll call complete")
    end,

    onStop = function(reason: string)
        api.team.leave()
        api.log("duo stopped:", reason)
    end,
}
